"""Step 9a1 (LoRA): LLaVA-OneVision fine-tuned with low-rank adapters on the shared Step 9a rows.

One run is one setting (input style, learning rate, rank, training rows, seed). Kept from Step 9a2's LoRA
(`qwen_lora.py`), so the two models can be put in one figure: the rows, the prompt, the score (logit A - logit B),
the loss (binary cross-entropy on that difference), AdamW with weight decay 0.01, a constant learning rate, the
gradient norm clipped at 1, 16 rows per optimizer step, adapters on the q and v projections of the language model's
attention, alpha = 2 * rank, adapter dropout 0.05.

What differs, and why:

  adapters   written here (no `peft`) and put into the model in place, so `llava_eval.answer` and `score_rows`
             run on the adapted model unchanged. The definition is peft's default:
             W x + (alpha / rank) B A dropout(x), A Kaiming-uniform, B zero, so the adapted model starts as the
             zero-shot model. A and B are float32 also when the model is bfloat16 (an Adam step of 1e-5 on a
             weight of 0.01 is below bfloat16's resolution).
  batches    rows go through the model `batch` at a time; `accumulation` batches make one optimizer step
  curve      a fixed training subset, the selection rows and the evaluation rows are scored before any step
             (point 0 = zero-shot) and `evals_per_epoch` times per epoch; every point's scores are saved
  selection  the kept point has the lowest log loss on the selection rows: validation rows of the same days that
             are not evaluation rows (`rank_in_day` 40 and up in `rows_valid.parquet`). Step 9a2's rule (lowest
             log loss on the evaluation rows) is reported next to it.
  resume     adapters, optimizer and random state are saved every `save_every` optimizer steps; a restart
             continues there, and a finished run continues when `epochs` is raised
"""
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import indicator_cnn as ic
import llava_eval as le
from qwen_eval import answer_ids

__version__ = "2026-12-04.1"

LM_QV = r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)"                    # Step 9a2's targets
LM_ATTENTION = r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
SPLITS = ("train_eval", "select", "eval")


# ----------------------------------------------------------------------------- adapters

class LoRALinear(torch.nn.Module):
    """A frozen Linear plus a trainable low-rank update: base(x) + (alpha / rank) * B A dropout(x)."""

    def __init__(self, base, rank, alpha, dropout, generator=None):
        super().__init__()
        assert isinstance(base, torch.nn.Linear), type(base)
        self.base = base
        a = torch.empty(rank, base.in_features)
        torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
        device = base.weight.device
        self.A = torch.nn.Parameter(a.to(device))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, rank, device=device))
        self.scale = alpha / rank
        self.drop = torch.nn.Dropout(dropout)

    def forward(self, x):
        y = self.base(x)
        f = torch.nn.functional.linear
        return y + (f(f(self.drop(x).to(self.A.dtype), self.A), self.B) * self.scale).to(y.dtype)


def add(model, rank, alpha, dropout=0.05, targets=LM_QV, seed=0):
    """Freeze `model` and wrap every Linear whose full name matches `targets`. Returns {name: LoRALinear}."""
    pattern = re.compile(targets)
    names = [n for n, m in model.named_modules() if pattern.fullmatch(n)]
    assert names, f"no module matches {targets}"
    model.requires_grad_(False)
    generator = torch.Generator().manual_seed(seed)
    adapters = {}
    for name in names:
        parent, _, child = name.rpartition(".")
        parent = model.get_submodule(parent)
        adapters[name] = LoRALinear(getattr(parent, child), rank, alpha, dropout, generator)
        setattr(parent, child, adapters[name])
    training(adapters, False)
    return adapters


def weights(adapters):
    return [p for m in adapters.values() for p in (m.A, m.B)]


def state(adapters):
    return {f"{n}.{k}": getattr(m, k).detach().cpu().clone() for n, m in adapters.items() for k in ("A", "B")}


def load_state(adapters, saved):
    assert set(saved) == set(state(adapters)), "the saved adapters are for other modules"
    with torch.no_grad():
        for n, m in adapters.items():
            for k in ("A", "B"):
                getattr(m, k).copy_(saved[f"{n}.{k}"])


def training(adapters, on):
    """Only the adapters' dropout is switched; the model itself stays in eval mode."""
    for m in adapters.values():
        m.drop.train(on)


# ----------------------------------------------------------------------------- scores

def _difference(model, processor, style, numbers, chart, idx, ids, canvas):
    p = next(model.parameters())
    batch = le.encode(processor, [le.canvas(chart.image(int(j)), canvas) for j in idx],
                      [le.prompt(style, numbers.iloc[int(j)]) for j in idx], p.device, p.dtype)
    a, b, _ = le.answer(model, batch, ids)
    return a - b


@torch.inference_mode()
def score(model, processor, style, numbers, chart, ids, n=None, batch=8, canvas="tiles"):
    """logit A - logit B of the first `n` rows (all by default), float64."""
    n = len(numbers) if n is None else n
    out = [_difference(model, processor, style, numbers, chart, range(i, min(i + batch, n)), ids, canvas).double().cpu()
           for i in range(0, n, batch)]
    return torch.cat(out).numpy()


def metrics(y, z):
    p = 1.0 / (1.0 + np.exp(-np.asarray(z, np.float64)))
    y = np.asarray(y, np.float64)
    return dict(log_loss=le._ll(y, p), auc=float(ic._auc(y, p)), brier=float(np.mean((p - y) ** 2)))


# ----------------------------------------------------------------------------- training (resumable)

def _save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train(model, processor, adapters, style, data, folder, lr, epochs, batch=4, accumulation=4, weight_decay=0.01,
          clip=1.0, evals_per_epoch=2, train_eval=2_000, seed=69, canvas="tiles", eval_batch=8, save_every=25,
          stop_after=None, log=print):
    """Train the adapters and score every point of the curve. `data[split]` = (rows, numbers, chart) for the
    splits "train", "select" and "eval"; the fixed training subset is the first `train_eval` training rows.
    Writes history.csv (one row per point), steps.csv (loss of every optimizer step), scores/<split>_<point>.npy,
    best_select.pt (adapters of the point with the lowest selection log loss) and last.pt (to resume).
    `stop_after`: return after that many optimizer steps (a test of the restart). Returns the history."""
    folder = Path(folder)
    (folder / "scores").mkdir(parents=True, exist_ok=True)
    ids = answer_ids(processor.tokenizer)
    device = next(model.parameters()).device
    params = weights(adapters)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    rows, numbers, chart = data["train"]
    y = torch.tensor(rows.label.to_numpy(), dtype=torch.float32, device=device)
    n, group = len(rows), batch * accumulation
    per_epoch = math.ceil(n / group)
    marks = {math.ceil(per_epoch * j / evals_per_epoch) for j in range(1, evals_per_epoch + 1)}
    train_eval = min(train_eval, n)
    labels = dict(train_eval=rows.label.to_numpy()[:train_eval], select=data["select"][0].label.to_numpy(),
                  eval=data["eval"][0].label.to_numpy())
    s = dict(epoch=1, step_in_epoch=0, step=0, rows_seen=0, loss_sum=0.0, loss_rows=0, points=[], steps=[], seconds=0.0,
             eval_seconds=0.0, best=float("inf"))
    last = folder / "last.pt"

    def save():
        extra = dict(cuda_rng=torch.cuda.get_rng_state(device)) if device.type == "cuda" else {}
        _save(dict(s, adapters=state(adapters), optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(),
                   **extra), last)
        pd.DataFrame(s["steps"], columns=["step", "loss"]).to_csv(folder / "steps.csv", index=False)

    def point(progress):
        tick = time.perf_counter()
        training(adapters, False)
        k = len(s["points"])
        rec = dict(point=k, epoch=progress, step=s["step"], rows_seen=s["rows_seen"],
                   train_loss=s["loss_sum"] / s["loss_rows"] if s["loss_rows"] else float("nan"))
        for split in SPLITS:
            _, nums, ch = data["train" if split == "train_eval" else split]
            z = score(model, processor, style, nums, ch, ids, train_eval if split == "train_eval" else None,
                      eval_batch, canvas)
            assert np.isfinite(z).all(), f"non-finite scores at point {k}"
            np.save(folder / "scores" / f"{split}_{k:03d}.npy", z)
            rec.update({f"{split}_{name}": v for name, v in metrics(labels[split], z).items()})
        s["eval_seconds"] += time.perf_counter() - tick
        rec.update(train_seconds=s["seconds"], eval_seconds=s["eval_seconds"],
                   peak_gib=torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0)
        s["points"].append(rec)
        s["loss_sum"], s["loss_rows"] = 0.0, 0
        if rec["select_log_loss"] < s["best"]:
            s["best"] = rec["select_log_loss"]
            _save(dict(point=k, adapters=state(adapters)), folder / "best_select.pt")
        pd.DataFrame(s["points"]).to_csv(folder / "history.csv", index=False)
        log(f"  point {k} (epoch {progress:.2f}): train {rec['train_loss']:.4f} | train subset "
            f"{rec['train_eval_log_loss']:.4f} | selection {rec['select_log_loss']:.4f} | evaluation "
            f"{rec['eval_log_loss']:.4f}, AUC {rec['eval_auc']:.4f}")

    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        load_state(adapters, saved.pop("adapters"))
        optimizer.load_state_dict(saved.pop("optimizer"))
        torch.set_rng_state(saved.pop("torch_rng"))
        if "cuda_rng" in saved:
            torch.cuda.set_rng_state(saved.pop("cuda_rng"), device)
        s.update(saved)
        log(f"  resuming at epoch {s['epoch']}, optimizer step {s['step']:,} ({len(s['points'])} points saved)")
    else:
        torch.manual_seed(seed)
        point(0.0)
        save()

    bce = torch.nn.functional.binary_cross_entropy_with_logits
    for epoch in range(s["epoch"], epochs + 1):
        order = np.random.default_rng(seed + epoch).permutation(n)
        for i in range(s["step_in_epoch"], per_epoch):
            tick = time.perf_counter()
            training(adapters, True)
            rows_now = order[i * group:(i + 1) * group]
            optimizer.zero_grad(set_to_none=True)
            total = 0.0
            for j in range(0, len(rows_now), batch):
                idx = rows_now[j:j + batch]
                loss = bce(_difference(model, processor, style, numbers, chart, idx, ids, canvas), y[idx], reduction="sum")
                (loss / len(rows_now)).backward()
                total += float(loss.detach())
            assert math.isfinite(total), f"non-finite loss at optimizer step {s['step'] + 1}"
            torch.nn.utils.clip_grad_norm_(params, clip)
            optimizer.step()
            s["step"] += 1
            s["step_in_epoch"] = i + 1
            s["loss_sum"] += total
            s["loss_rows"] += len(rows_now)
            s["rows_seen"] += len(rows_now)
            s["steps"].append([s["step"], total / len(rows_now)])
            s["seconds"] += time.perf_counter() - tick
            if s["step"] % 50 == 0:
                log(f"  epoch {epoch}: step {i + 1:,}/{per_epoch:,}, loss {s['loss_sum'] / s['loss_rows']:.4f}, "
                    f"{s['seconds'] / s['rows_seen']:.3f} s per training row")
            if i + 1 in marks:
                point(epoch - 1 + (i + 1) / per_epoch)
                save()
            elif s["step"] % save_every == 0:
                save()
            if stop_after is not None and s["step"] >= stop_after:
                save()
                return pd.DataFrame(s["points"])
        s["epoch"], s["step_in_epoch"] = epoch + 1, 0
        save()
    training(adapters, False)
    return pd.DataFrame(s["points"])


# ----------------------------------------------------------------------------- which point is reported

def choices(history):
    """The points that are reported: zero-shot, the one chosen on the selection rows, Step 9a2's rule, the last."""
    h = history.set_index("point")
    return dict(zero_shot=0, lora=int(h.select_log_loss.idxmin()), lora_9a2=int(h.eval_log_loss.idxmin()),
                lora_last=int(h.index.max()))
