"""Cells of MindFlow Step 9a1, LoRA (LLaVA-OneVision fine-tuned on the shared Step 9a rows)."""
from cells import code, md, setup


def llava_lora_cells():
    c = [md("""
# MindFlow Step 9a1 · LLaVA with LoRA

**Question.** `Step9a1_LLaVA` found that LLaVA-OneVision out of the box is at chance on our pictures, and that a
linear head on its frozen features stays below the CNN. Does fine-tuning the model with low-rank adapters (LoRA)
reach the CNN, and how does that depend on the learning rate, the rank and the number of epochs?

**One run of this notebook is one setting.** The ablation is a set of runs that differ in one line each
(`LR`, `RANK`, `EPOCHS`, `STYLE`), on the same rows:

| | |
|---|---|
| task, prompt, score | as Step 9a1 / 9a2: next 5-minute absolute return above the stock's training median; score = sigmoid(logit A − logit B) |
| training rows | `rows_train.parquet`, `order < TRAIN_ROWS` (50,000 in the full protocol) |
| evaluation rows | `rows_valid.parquet`, `rank_in_day < 40`: the 9,640 rows every Step 9a result is reported on |
| selection rows | `rows_valid.parquet`, `40 <= rank_in_day < 40 + SELECT_PER_DAY`: the same days, no evaluation row |
| adapters | on the q and v projections of the language model's attention (Step 9a2's choice), alpha = 2 × rank, dropout 0.05 |
| training | binary cross-entropy on logit A − logit B, AdamW (weight decay 0.01), constant learning rate, gradient norm clipped at 1, 16 rows per optimizer step |
| curve | before any step (point 0 = zero-shot) and `EVALS_PER_EPOCH` times per epoch: log loss and AUC on a fixed training subset, the selection rows and the evaluation rows |
| reported | the point with the lowest log loss **on the selection rows**, scored on the evaluation rows and paired with the CNN that reads the same input (day bootstrap). Step 9a2's rule (lowest log loss on the evaluation rows) and the last point are shown next to it |

Validation 2023 only; the test years are not touched.
""")]
    cells = setup("""
import chartcnn
import indicator_cnn as ic
import llava_eval as le
import llava_lora as ll
import matplotlib.pyplot as plt
print("llava_lora", ll.__version__, "| llava_eval", le.__version__, "| indicator_cnn", ic.__version__)
""")
    old = "if LOCAL_TEST:\n    HERE, LOCAL_ROOT"
    assert old in cells[1]["source"]
    cells[1]["source"] = cells[1]["source"].replace(old, 'if LOCAL_TEST or "MINDFLOW_HERE" in os.environ:\n    HERE, LOCAL_ROOT')
    cells[0]["source"] += ("\nOutside Colab (HPC) run it with `python MindFlow/tools/run_notebook.py <home> Step9a1_LLaVA_LoRA "
                           "--set QUICK=False --set LR=1e-4 ...`.")
    c += cells
    c += [md("""
## 2. Configuration
`QUICK = True`: 2,000 training rows, 1 epoch, 4 evaluation rows per day. It checks that the run trains, saves and
resumes on this GPU, and gives the seconds per training row. `QUICK = False` is the protocol: 50,000 training rows,
8 epochs, 40 evaluation rows per day.

**To resume** (after a time limit or a disconnect) set `RUN_ID` to the run's id and run again: training continues at
the last saved optimizer step. The same continues a finished run for more epochs (raise `EPOCHS`). Every other
setting must be the one the run was started with.

`BATCH × ACCUMULATION` is the number of rows per optimizer step (16, as Step 9a2). Lower `BATCH` and raise
`ACCUMULATION` if the GPU runs out of memory (the 7B model: `BATCH = 1`, `ACCUMULATION = 16`).
"""), code("""
SMOKE = LOCAL_TEST
assert DEVICE.type == "cuda" or SMOKE, "Select a GPU runtime"
RUN_ID = None
MODEL = "0.5b"                       # "0.5b" or "7b"
STYLE = "6b"                         # "6b": picture + 43 numbers as text; "6d": the pure_all picture alone
QUICK = True
LR = 5e-5
RANK = 8
ALPHA = None                         # None: 2 * RANK
DROPOUT = 0.05
TARGETS = ll.LM_QV                   # the Linear layers that get adapters (regular expression on module names)
TRAIN_ROWS = 2_000 if QUICK else 50_000
EPOCHS = 1 if QUICK else 8
BATCH = 4                            # rows per forward pass
ACCUMULATION = 4                     # forward passes per optimizer step
EVALS_PER_EPOCH = 2
EVAL_PER_DAY = 4 if QUICK else 40    # evaluation rows: rank_in_day < EVAL_PER_DAY
SELECT_FROM = 40                     # selection rows: SELECT_FROM <= rank_in_day < SELECT_FROM + SELECT_PER_DAY
SELECT_PER_DAY = 2 if QUICK else 20
TRAIN_EVAL_ROWS = 200 if QUICK else 2_000   # the fixed training subset (the first rows of the training order)
SEED = 69
CANVAS = "tiles"                     # as Step 9a1
EVAL_BATCH = 8
FOUR_BIT = False
N_BOOT = 300
RELEASE_RUNTIME = True               # disconnect the runtime when the notebook finishes (saves compute units)
if SMOKE:
    TRAIN_ROWS, EPOCHS, BATCH, ACCUMULATION, EVAL_PER_DAY, TRAIN_EVAL_ROWS, EVAL_BATCH, N_BOOT = 24, 2, 2, 2, 2, 8, 2, 20
    SELECT_FROM, SELECT_PER_DAY = EVAL_PER_DAY, 2      # the synthetic days are short
assert SELECT_FROM >= 40 or SMOKE, "selection rows must not be evaluation rows"
LORA_ALPHA = 2 * RANK if ALPHA is None else ALPHA
MODEL_ID = le.MODELS[MODEL]
SHARED = HERE / "runs" / "step9a_shared"
assert (SHARED / "rows_valid.parquet").exists(), "run tools/make_llm_rows.py first (Step 9a shared rows)"
INFO = json.loads((SHARED / "rows.json").read_text())
STEP6D_DIR = mf.run_folder(HERE, "6d") / INFO["step6d"]
STEP6B_DIR = mf.run_folder(HERE, "6b") / INFO["step6b"]
CELL = INFO["cell"]
from datetime import datetime, timezone
RESUME = RUN_ID is not None
if RUN_ID is None:                   # (indented so that `run_notebook.py --set RUN_ID=...` finds one line)
    RUN_ID = "local_smoke" if SMOKE else datetime.now(timezone.utc).strftime(f"lora_{MODEL}_{STYLE}_lr{LR:g}_r{RANK}_%Y%m%d_%H%M%S")
RUN_DRIVE = HERE / "runs" / "step9a1_llava_lora" / RUN_ID
assert RUN_DRIVE.exists() or not RESUME, f"{RUN_DRIVE} not found"
if SMOKE and RUN_DRIVE.exists():
    shutil.rmtree(RUN_DRIVE)
RUN_DRIVE.mkdir(parents=True, exist_ok=True)
SIGNATURE = dict(model=MODEL_ID, style=STYLE, lr=LR, rank=RANK, alpha=LORA_ALPHA, dropout=DROPOUT, targets=TARGETS,
                 train_rows=TRAIN_ROWS, batch=BATCH, accumulation=ACCUMULATION, evals_per_epoch=EVALS_PER_EPOCH,
                 eval_per_day=EVAL_PER_DAY, select_from=SELECT_FROM, select_per_day=SELECT_PER_DAY,
                 train_eval_rows=TRAIN_EVAL_ROWS, seed=SEED, canvas=CANVAS, four_bit=FOUR_BIT, question=le.QUESTION,
                 legend=le.LEGEND, shared_rows=INFO["version"], step6d=INFO["step6d"], step6b=INFO["step6b"], tiny=SMOKE)
spath = RUN_DRIVE / "signature.json"
if spath.exists():
    old = json.loads(spath.read_text())
    assert old == json.loads(json.dumps(SIGNATURE)), "this RUN_ID was made with other settings: use a new run"
_ = spath.write_text(json.dumps(SIGNATURE, indent=2))
print("RUN_ID:", RUN_ID, "->", RUN_DRIVE)
print(f"{MODEL_ID} | {le.STYLE_LABEL[STYLE]} | lr {LR:g}, rank {RANK}, alpha {LORA_ALPHA} | "
      f"{TRAIN_ROWS:,} training rows x {EPOCHS} epochs, {BATCH * ACCUMULATION} rows per step")
"""), md("""
## 3. Rows and inputs
"""), code("""
KEYS = ["security_index", "end_index"]
V = pd.read_parquet(SHARED / "rows_valid.parquet")
T = pd.read_parquet(SHARED / "rows_train.parquet")
by = ["rank_in_day", "decision_date"]
EV = V[V.rank_in_day < EVAL_PER_DAY].sort_values(by).reset_index(drop=True)
SEL = V[(V.rank_in_day >= SELECT_FROM) & (V.rank_in_day < SELECT_FROM + SELECT_PER_DAY)].sort_values(by).reset_index(drop=True)
TR = T[T.order < TRAIN_ROWS].sort_values("order").reset_index(drop=True)
assert len(SEL) and len(TR) and len(EV)
assert not set(map(tuple, SEL[KEYS].to_numpy())) & set(map(tuple, EV[KEYS].to_numpy())), "a selection row is an evaluation row"
ref = pd.read_parquet(STEP6D_DIR / CELL["name"] / "predictions.parquet")
REFS = [f"score_{n}" for n in ("pure_pure_all", "final", "hgb_tab43") if f"score_{n}" in ref]
PRED = EV[KEYS + ["decision_date", "label", "rank_in_day"]].merge(
    ref[KEYS + ["label"] + REFS].rename(columns={"label": "ref_label"}), on=KEYS, how="left", validate="one_to_one")
assert (PRED.label == PRED.ref_label).all(), "labels differ from Step 6d's predictions file"
PRED = PRED.drop(columns="ref_label")
for name, rows in (("training", TR), ("selection", SEL), ("evaluation", EV)):
    print(f"{name:10s} {len(rows):>7,} rows on {rows.decision_date.nunique()} days, positive share {rows.label.mean():.4f}")

store = chartcnn.Store(PREPARED)
t0 = time.perf_counter()
CTX = le.context(store, STEP6B_DIR, STEP6D_DIR)
DATA = {}
for name, rows in (("train", TR), ("select", SEL), ("eval", EV)):
    numbers, charts = le.inputs(store, PREPARED, rows, CTX)
    DATA[name] = (rows, numbers, charts[STYLE])
print(f"inputs ready in {(time.perf_counter() - t0) / 60:.1f} min")
"""), md("""
## 4. The model and its adapters
Everything is frozen except the adapters. With B = 0 the adapted model is the zero-shot model, so point 0 of the
curve is Step 9a1's zero-shot score on these rows.
"""), code("""
if FOUR_BIT and not SMOKE:
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=True)
import transformers
t0 = time.perf_counter()
model, processor = le.load(MODEL_ID, DEVICE, four_bit=FOUR_BIT, tiny=SMOKE)
ADAPTERS = ll.add(model, RANK, LORA_ALPHA, DROPOUT, TARGETS, SEED)
PARAMS = le.parameters(model)
DTYPE = str(next(model.parameters()).dtype)
GPU = torch.cuda.get_device_name() if DEVICE.type == "cuda" else "cpu"
print(f"{MODEL_ID}: {PARAMS['total']:,} parameters, {DTYPE}, loaded in {time.perf_counter() - t0:.0f} s on {GPU}")
print(f"adapters on {len(ADAPTERS)} layers: {PARAMS['trainable']:,} trainable parameters "
      f"({PARAMS['trainable'] / PARAMS['total']:.4%}), {ll.weights(ADAPTERS)[0].dtype}")
SETTINGS_FILE = RUN_DRIVE / ("settings_resume.json" if RESUME else "settings.json")
_ = SETTINGS_FILE.write_text(json.dumps(dict(
    SIGNATURE, llava_lora=ll.__version__, llava_eval=le.__version__, run_id=RUN_ID, quick=QUICK, epochs=EPOCHS,
    eval_batch=EVAL_BATCH, n_boot=N_BOOT, cell=CELL, parameters=PARAMS, adapter_layers=len(ADAPTERS), dtype=DTYPE,
    gpu=GPU, model_revision=getattr(model.config, "_commit_hash", None), optimizer="AdamW", weight_decay=0.01,
    gradient_clip=1.0, rows=dict(train=len(TR), select=len(SEL), eval=len(EV)),
    torch=torch.__version__, transformers=transformers.__version__, bundle=mf.BUNDLE_NAME), indent=2, default=str))
"""), md("""
## 5. Training
Each point prints the mean training loss since the last point, then the log loss on the fixed training subset
(dropout off), the selection rows and the evaluation rows. 0.6931 is a coin flip.
"""), code("""
H = ll.train(model, processor, ADAPTERS, STYLE, DATA, RUN_DRIVE, lr=LR, epochs=EPOCHS, batch=BATCH,
             accumulation=ACCUMULATION, evals_per_epoch=EVALS_PER_EPOCH, train_eval=TRAIN_EVAL_ROWS, seed=SEED,
             canvas=CANVAS, eval_batch=EVAL_BATCH)
del model
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()
"""), md("""
## 6. The chosen point against the CNN (same rows)
`reference` is the CNN that reads the same input: Step 6b's final model for the 6b style, Step 6d's `pure_all` for
the 6d style. Differences are model − reference with 95% intervals from resampling whole days; for log loss, lower
is better.
"""), code("""
H = pd.read_csv(RUN_DRIVE / "history.csv").set_index("point")
STEPS = pd.read_csv(RUN_DRIVE / "steps.csv")
PICK = ll.choices(H.reset_index())
LEVEL = dict(zero_shot="zero-shot (point 0)", lora="LoRA, point chosen on the selection rows",
             lora_9a2="LoRA, Step 9a2's rule (best point on the evaluation rows)", lora_last="LoRA, last point")
r = f"score_{le.CNN[STYLE]}"
pairs = [(x, None) for x in REFS]
for k, point in PICK.items():
    z = np.load(RUN_DRIVE / "scores" / f"eval_{point:03d}.npy")
    assert len(z) == len(PRED)
    PRED[f"{STYLE}_{k}"] = 1.0 / (1.0 + np.exp(-z))
    pairs.append((f"{STYLE}_{k}", r if r in PRED else None))
TABLE = le.compare(PRED, pairs, N_BOOT)
extra = pd.DataFrame([dict(model=f"{STYLE}_{k}", level=LEVEL[k], point=p, epoch=H.epoch[p], train_rows=len(TR),
                           trainable=PARAMS["trainable"] if p else 0) for k, p in PICK.items()])
TABLE = TABLE.merge(extra, on="model", how="left")
TABLE["input_style"] = np.where(TABLE.level.notna(), STYLE, "")
for name, value in (("lr", LR), ("rank", RANK), ("alpha", LORA_ALPHA), ("parameters", PARAMS["total"])):
    TABLE[name] = np.where(TABLE.level.notna(), value, np.nan)
SECONDS_PER_ROW = H.train_seconds.iloc[-1] / max(H.rows_seen.iloc[-1], 1)
TABLE["train_seconds_per_row"] = np.where(TABLE.level.notna(), SECONDS_PER_ROW, np.nan)
TABLE["gpu"] = np.where(TABLE.level.notna(), GPU, "")
PRED.to_parquet(RUN_DRIVE / "predictions.parquet", index=False)
TABLE.to_csv(RUN_DRIVE / "summary.csv", index=False)
show = ["model", "level", "epoch", "auc", "log_loss", "brier", "reference", "auc_diff", "auc_low", "auc_high",
        "auc_verdict", "log_loss_diff", "ll_low", "ll_high", "ll_verdict"]
display(TABLE[[k for k in show if k in TABLE]].round(4))
display(H.round(4))
"""), md("""
## 7. Learning curves
Left: the loss of every optimizer step (grey) and its running mean. Middle and right: the points of the curve.
The dashed line is the CNN on the evaluation rows; the vertical line is the point chosen on the selection rows.
"""), code("""
t = TABLE.set_index("model")
per_epoch = STEPS.step.max() / H.epoch.max()
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].plot(STEPS.step / per_epoch, STEPS.loss, color="0.8", lw=0.6)
ax[0].plot(STEPS.step / per_epoch, STEPS.loss.rolling(max(len(STEPS) // 40, 1), min_periods=1).mean(), color="C0", label="training loss (running mean)")
ax[0].plot(H.epoch, H.train_eval_log_loss, "o-", color="C1", ms=4, label="fixed training subset (dropout off)")
ax[0].set_title("Training")
for name, color in (("train_eval", "C1"), ("select", "C2"), ("eval", "C3")):
    label = dict(train_eval="fixed training subset", select="selection rows", eval="evaluation rows")[name]
    ax[1].plot(H.epoch, H[f"{name}_log_loss"], "o-", color=color, ms=4, label=label)
    if name != "train_eval":
        ax[2].plot(H.epoch, H[f"{name}_auc"], "o-", color=color, ms=4, label=label)
if r in t.index:
    ax[1].axhline(t.log_loss[r], color="k", ls="--", lw=1, label=f"CNN {t.log_loss[r]:.4f}")
    ax[2].axhline(t.auc[r], color="k", ls="--", lw=1, label=f"CNN {t.auc[r]:.4f}")
ax[1].axhline(np.log(2), color="0.6", ls=":", lw=1); ax[2].axhline(0.5, color="0.6", ls=":", lw=1)
ax[1].set_title("Log loss (lower is better)"); ax[2].set_title("AUC")
for a in ax:
    a.axvline(H.epoch[PICK["lora"]], color="0.5", lw=0.8)
    a.set_xlabel("epoch"); a.legend(fontsize=7, frameon=False)
    a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylim(H.train_eval_log_loss.min() - 0.03, max(np.log(2) + 0.03, H.train_eval_log_loss.max() + 0.01))
fig.suptitle(f"{MODEL_ID.split('/')[-1]}, {STYLE} input, lr {LR:g}, rank {RANK}, {len(TR):,} training rows", fontsize=10)
fig.tight_layout(); fig.savefig(RUN_DRIVE / "learning_curves.png", dpi=150); plt.show()
"""), md("""
## 8. Takeaways
"""), code("""
best = H.loc[PICK["lora"]]
lines = [f"# Step 9a1 LoRA, {MODEL_ID}" + (" (QUICK)" if QUICK else ""), "",
         f"{le.STYLE_LABEL[STYLE]}. lr {LR:g}, rank {RANK}, alpha {LORA_ALPHA}, dropout {DROPOUT}; adapters on "
         f"{len(ADAPTERS)} layers, {PARAMS['trainable']:,} trainable of {PARAMS['total']:,} parameters. "
         f"{len(TR):,} training rows, {H.epoch.max():.0f} epochs, {BATCH * ACCUMULATION} rows per step; "
         f"{SECONDS_PER_ROW:.3f} s per training row, peak {H.peak_gib.max():.1f} GiB, {DTYPE}, {GPU}.",
         f"{len(EV):,} evaluation rows and {len(SEL):,} selection rows on {EV.decision_date.nunique()} days of 2023.", ""]
for x in REFS:
    lines.append(f"- {x[6:]} (reference): AUC {t.auc[x]:.4f}, log loss {t.log_loss[x]:.4f}")
for k in PICK:
    x = t.loc[f"{STYLE}_{k}"]
    vs = (f"; vs {x.reference[6:]}: AUC {x.auc_diff:+.4f} [{x.auc_low:+.4f}, {x.auc_high:+.4f}] {x.auc_verdict}, "
          f"log loss {x.log_loss_diff:+.4f} [{x.ll_low:+.4f}, {x.ll_high:+.4f}] {x.ll_verdict}") if isinstance(x.get("reference"), str) else ""
    lines.append(f"- {x.level} (epoch {x.epoch:.1f}): AUC {x.auc:.4f}, log loss {x.log_loss:.4f}{vs}")
last = H.iloc[-1]
lines += ["", f"At the chosen point the fixed training subset's log loss is {best.train_eval_log_loss:.4f} and the "
          f"selection rows' {best.select_log_loss:.4f}; at the last point {last.train_eval_log_loss:.4f} and "
          f"{last.select_log_loss:.4f}. "
          + ("The selection log loss was still at its lowest at the last point: more epochs may help."
             if PICK["lora"] == PICK["lora_last"] else "The selection log loss was lowest before the last point."),
          "", "`lora` is chosen on rows that are not evaluation rows; `lora_9a2` is chosen on the evaluation rows "
          "(Step 9a2's rule), so it is slightly optimistic. Validation 2023 only; no test rows were read."]
(RUN_DRIVE / "takeaways.md").write_text("\\n".join(lines) + "\\n")
display(Markdown("\\n".join(lines)))
print("saved to", RUN_DRIVE)
"""), code("""
if RELEASE_RUNTIME and "google.colab" in sys.modules:
    from google.colab import drive, runtime
    drive.flush_and_unmount()
    runtime.unassign()
""")]
    return c
