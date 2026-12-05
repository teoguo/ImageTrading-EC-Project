"""Cells of MindFlow Step 9a1 (LLaVA-OneVision on the shared Step 9a rows)."""
from cells import code, md, setup


def llava_cells():
    c = [md("""
# MindFlow Step 9a1 · LLaVA validation

**Question.** A 0.8M-parameter CNN trained on our pictures ties gradient-boosted trees on the 5-minute volatility
target. Does a general multimodal model (LLaVA-OneVision, 0.9B or 8B parameters) read the same pictures: out of the
box, and with a linear head on its frozen features? (`Step9a1_LLaVA_LoRA` fine-tunes it.)

Step 9a2 (`Step9a2_Qwen`) asks the same of Qwen2.5-VL. Both steps share:

| | |
|---|---|
| task | is the next 5-minute absolute return above the stock's training-period median (`vol_h1`)? |
| evaluation rows | `runs/step9a_shared/rows_valid.parquet`, `rank_in_day < 40`: 9,640 rows on the 241 days of 2023 |
| training rows | `rows_train.parquet`, `order < N` (nested, spread evenly over the 1,721 training days) |
| inputs | **6d style**: the `pure_all` picture alone · **6b style**: Step 6b's picture + its 43 standardised numbers as text |
| prompt and score | Step 9a2's legend, number format and question (imported from `qwen_eval.py`); score = sigmoid(logit A − logit B) |
| references | the saved scores of Step 6d (`pure_all`), Step 6b (final model) and HGB 43 on exactly these rows |

| level | what is trained | this notebook |
|---|---|---|
| zero-shot | nothing | the answer logits; also recalibrated with a 2-parameter fit on training rows (order unchanged) |
| frozen-feature probe | a linear head on the final hidden state at the answer position | (a) logistic regression, strength chosen by cross-validation over training days; (b) Step 9a2's head and rule (best of 12 epochs on the evaluation rows) |
| LoRA | adapters in the language model | `Step9a1_LLaVA_LoRA` (one run per setting) |

The model reads each row once: the answer logits and the probe's embedding come from the same forward pass.
The picture is padded with black to whole 384-pixel tiles, so every tile LLaVA sees is an exact copy of our picture
(`CANVAS = "raw"` lets the processor resize it instead). Validation 2023 only; the test years are not touched.
""")]
    cells = setup("""
import chartcnn
import indicator_cnn as ic
import llava_eval as le
import matplotlib.pyplot as plt
print("llava_eval", le.__version__, "| indicator_cnn", ic.__version__)
""")
    # Outside Colab (HPC): `tools/run_notebook.py` sets MINDFLOW_HERE without the synthetic-data switch.
    old = "if LOCAL_TEST:\n    HERE, LOCAL_ROOT"
    assert old in cells[1]["source"]
    cells[1]["source"] = cells[1]["source"].replace(old, 'if LOCAL_TEST or "MINDFLOW_HERE" in os.environ:\n    HERE, LOCAL_ROOT')
    cells[0]["source"] += "\nOutside Colab (HPC) run it with `python MindFlow/tools/run_notebook.py <home> Step9a1_LLaVA --set ...`."
    c += cells
    c += [md("""
## 2. Configuration
`QUICK = True` reads 4 evaluation rows per day (964) and 500 training rows: a timing run and a first look.
`QUICK = False` is the Step 9a protocol: 40 per day (9,640) and the training sizes in `TRAIN_SIZES`
(`[2_000]`, or several nested sizes such as `[2_000, 10_000, 50_000]`: the rows are scored once and a probe is
fitted on each prefix).
The rows are nested, so a finished `QUICK` run continues as the full run: set `RUN_ID` to its id, `QUICK = False`,
Run all. The same works after a disconnect (scores are saved every 128 rows).

`MODEL = "0.5b"` fits a T4. `"7b"` needs an L4 or A100; on a T4 set `FOUR_BIT = True`.
High-RAM is needed for the realized-volatility tables (as in Step 6d).
"""), code("""
SMOKE = LOCAL_TEST
assert DEVICE.type == "cuda" or SMOKE, "Select a GPU runtime"
RUN_ID = None
MODEL = "0.5b"                       # "0.5b" or "7b"
QUICK = True
EVAL_PER_DAY = 4 if QUICK else 40
TRAIN_SIZES = [500] if QUICK else [2_000]   # probe training rows `order < N`, one probe per N (nested sizes)
STYLES = ["6d", "6b"]
CANVAS = "tiles"                     # "tiles" (exact pixels) or "raw" (the processor resizes)
BATCH = 8
FOUR_BIT = False
N_BOOT = 300
RELEASE_RUNTIME = True               # disconnect the runtime when the notebook finishes (saves compute units)
if SMOKE:
    EVAL_PER_DAY, TRAIN_SIZES, BATCH, N_BOOT = 2, [24, 48], 2, 20
TRAIN_ROWS = max(TRAIN_SIZES)        # the rows that are scored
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
    RUN_ID = "local_smoke" if SMOKE else datetime.now(timezone.utc).strftime(f"llava_{MODEL}_%Y%m%d_%H%M%S")
RUN_DRIVE = HERE / "runs" / "step9a1_llava" / RUN_ID
assert RUN_DRIVE.exists() or not RESUME, f"{RUN_DRIVE} not found"
RUN_DRIVE.mkdir(parents=True, exist_ok=True)
SIGNATURE = dict(model=MODEL_ID, canvas=CANVAS, four_bit=FOUR_BIT, question=le.QUESTION,
                 legend=le.LEGEND, shared_rows=INFO["version"], step6d=INFO["step6d"], step6b=INFO["step6b"], tiny=SMOKE)
spath = RUN_DRIVE / "signature.json"
if spath.exists() and not SMOKE:
    old = json.loads(spath.read_text())
    assert all(old.get(k) == v for k, v in SIGNATURE.items()), "this RUN_ID was made with other settings: use a new run"
_ = spath.write_text(json.dumps(SIGNATURE, indent=2))
print("RUN_ID:", RUN_ID, "->", RUN_DRIVE)
print("model:", MODEL_ID, "| canvas:", CANVAS, "| Step 6d run:", INFO["step6d"], "| Step 6b run:", INFO["step6b"])
"""), md("""
## 3. The shared rows, the CNN scores on them, and the two inputs
"""), code("""
KEYS = ["security_index", "end_index"]
V = pd.read_parquet(SHARED / "rows_valid.parquet")
T = pd.read_parquet(SHARED / "rows_train.parquet")
EV = V[V.rank_in_day < EVAL_PER_DAY].sort_values(["rank_in_day", "decision_date"]).reset_index(drop=True)
TR = T[T.order < TRAIN_ROWS].sort_values("order").reset_index(drop=True)
assert EV.groupby("decision_date").size().eq(EVAL_PER_DAY).all() or SMOKE
ref = pd.read_parquet(STEP6D_DIR / CELL["name"] / "predictions.parquet")
REFS = [f"score_{n}" for n in ("pure_pure_all", "final", "hgb_tab43") if f"score_{n}" in ref]
PRED = EV[KEYS + ["decision_date", "label", "rank_in_day"]].merge(
    ref[KEYS + ["label"] + REFS].rename(columns={"label": "ref_label"}), on=KEYS, how="left", validate="one_to_one")
assert (PRED.label == PRED.ref_label).all(), "labels differ from Step 6d's predictions file"
PRED = PRED.drop(columns="ref_label")
print(f"evaluation: {len(EV):,} rows on {EV.decision_date.nunique()} days, positive share {EV.label.mean():.4f}")
print(f"training:   {len(TR):,} rows on {TR.decision_date.nunique()} days, positive share {TR.label.mean():.4f}")

store = chartcnn.Store(PREPARED)
t0 = time.perf_counter()
CTX = le.context(store, STEP6B_DIR, STEP6D_DIR)
NUM, CHART = {}, {}
NUM["eval"], CHART["eval"] = le.inputs(store, PREPARED, EV, CTX)
NUM["train"], CHART["train"] = le.inputs(store, PREPARED, TR, CTX)
ROWS = {"eval": EV, "train": TR}
print(f"inputs ready in {(time.perf_counter() - t0) / 60:.1f} min | Step 6b picture: {CTX['final']} | "
      f"{NUM['eval'].shape[1]} numbers")
"""), md("""
### What the model is given
The first evaluation row in both styles: the canvas (black padding to whole tiles) and the full prompt.
"""), code("""
fig, ax = plt.subplots(1, len(STYLES), figsize=(4.2 * len(STYLES), 7))
for a, s in zip(np.atleast_1d(ax), STYLES):
    im = le.canvas(CHART["eval"][s].image(0), CANVAS)
    im.save(RUN_DRIVE / f"input_{s}.png")
    a.imshow(im, interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
    a.set_title(f"{le.STYLE_LABEL[s]}\\n{im.width}x{im.height}", fontsize=8)
fig.tight_layout(); plt.show()
for s in STYLES:
    text = le.prompt(s, NUM["eval"].iloc[0])
    (RUN_DRIVE / f"prompt_{s}.txt").write_text(text)
    print(f"--- prompt, {s} style ({len(text)} characters)\\n{text}\\n")
"""), md("""
## 4. The model
"""), code("""
if FOUR_BIT and not SMOKE:
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=True)
import transformers
t0 = time.perf_counter()
model, processor = le.load(MODEL_ID, DEVICE, four_bit=FOUR_BIT, tiny=SMOKE)
PARAMS = le.parameters(model)
DTYPE = str(next(model.parameters()).dtype)
GPU = torch.cuda.get_device_name() if DEVICE.type == "cuda" else "cpu"
REVISION = getattr(model.config, "_commit_hash", None)
print(f"{MODEL_ID}: {PARAMS['total']:,} parameters, {DTYPE}, loaded in {time.perf_counter() - t0:.0f} s on {GPU}")
print("answer token ids (A, B):", le.answer_ids(processor.tokenizer), "| transformers", transformers.__version__)
SETTINGS_FILE = RUN_DRIVE / ("settings_resume.json" if RESUME else "settings.json")
_ = SETTINGS_FILE.write_text(json.dumps(dict(
    SIGNATURE, llava_eval=le.__version__, run_id=RUN_ID, quick=QUICK, eval_per_day=EVAL_PER_DAY, train_sizes=TRAIN_SIZES, styles=STYLES, batch=BATCH,
    n_boot=N_BOOT, cell=CELL, parameters=PARAMS, dtype=DTYPE, gpu=GPU, model_revision=REVISION,
    torch=torch.__version__, transformers=transformers.__version__, bundle=mf.BUNDLE_NAME), indent=2, default=str))
"""), md("""
## 5. One pass over the rows: answer logits and embeddings
Evaluation rows first, then the probe's training rows. Each chunk of 128 rows is saved as it finishes.
"""), code("""
Z, E, SPEED = {}, {}, []
for s in STYLES:
    for split in ("eval", "train"):
        print(f"{le.STYLE_LABEL[s]}, {split} rows")
        Z[s, split], E[s, split] = le.score_rows(model, processor, s, ROWS[split], NUM[split], CHART[split][s],
                                                 RUN_DRIVE / s / f"{split}_chunks", BATCH, CANVAS)
        z = Z[s, split]
        chunks = z.drop_duplicates("chunk_seconds")
        SPEED.append(dict(input_style=s, split=split, rows=len(z), tokens_per_row=z.tokens.mean(),
                          seconds_per_row=chunks.chunk_seconds.sum() / len(z), peak_gib=z.chunk_peak_gib.max(),
                          batch=BATCH, gpu=GPU, dtype=DTYPE))
SPEED = pd.DataFrame(SPEED); SPEED.to_csv(RUN_DRIVE / "speed.csv", index=False)
display(SPEED.round(3))
del model
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()
"""), md("""
## 6. Zero-shot and the frozen-feature probes against the CNNs (same rows)
`reference` is the CNN that reads the same input: Step 6d's `pure_all` for the 6d style, Step 6b's final model for
the 6b style. Differences are model − reference with 95% intervals from resampling whole days; for log loss,
lower is better. 0.5 AUC and 0.6931 log loss are a coin flip.
"""), code("""
ytr, yev, dtr = TR.label.to_numpy(), EV.label.to_numpy(), TR.decision_date.to_numpy()
assert (TR.order.to_numpy() == np.arange(len(TR))).all() or SMOKE     # so the first n rows are `order < n`
SIZES = sorted({min(n, len(TR)) for n in TRAIN_SIZES})
TAG = {n: "" if len(SIZES) == 1 else f"_{n}" for n in SIZES}           # one size: the names of the first runs
LEVELS, METHODS, pairs = {}, {}, [(r, None) for r in REFS]
for s in STYLES:
    ze, zt = Z[s, "eval"], Z[s, "train"]
    assert (ze[KEYS].to_numpy() == PRED[KEYS].to_numpy()).all() and (zt[KEYS].to_numpy() == TR[KEYS].to_numpy()).all()
    r = f"score_{le.CNN[s]}"
    PRED[f"{s}_logit_a"], PRED[f"{s}_logit_b"] = ze.logit_a.to_numpy(), ze.logit_b.to_numpy()
    PRED[f"{s}_zero_shot"] = ze.prob.to_numpy()
    LEVELS[f"{s}_zero_shot"] = dict(input_style=s, level="zero-shot", trainable=0, train_rows=0)
    METHODS[s] = ["zero_shot"]
    zd = (zt.logit_a - zt.logit_b).to_numpy()
    for n in SIZES:
        t0 = time.perf_counter()
        PRED[f"{s}_zero_shot_cal{TAG[n]}"], cal = le.platt(zd[:n], ytr[:n], ze.logit_a - ze.logit_b)
        LEVELS[f"{s}_zero_shot_cal{TAG[n]}"] = dict(input_style=s, level="zero-shot, recalibrated on training rows",
                                                    trainable=2, train_rows=n, note=json.dumps(cal))
        PRED[f"{s}_probe{TAG[n]}"], info = le.probe_cv(E[s, "train"][:n], ytr[:n], dtr[:n], E[s, "eval"])
        LEVELS[f"{s}_probe{TAG[n]}"] = dict(input_style=s, level="probe (logistic regression, C by CV on training days)",
                                            trainable=info["parameters"], train_rows=n, note=f"C = {info['C']}")
        PRED[f"{s}_probe_9a2{TAG[n]}"], info = le.probe_9a2(E[s, "train"][:n], ytr[:n], E[s, "eval"], yev,
                                                            RUN_DRIVE / s / f"probe_9a2{TAG[n]}")
        LEVELS[f"{s}_probe_9a2{TAG[n]}"] = dict(input_style=s, level="probe (Step 9a2's head: best epoch on the evaluation rows)",
                                                trainable=info["parameters"], train_rows=n,
                                                note=f"best epoch {info['best_epoch']} of {info['epochs']}")
        METHODS[s] += [f"{k}{TAG[n]}" for k in ("zero_shot_cal", "probe", "probe_9a2")]
        print(f"{s}, {n:,} training rows: probes fitted in {time.perf_counter() - t0:.0f} s")
    pairs += [(f"{s}_{k}", r if r in PRED else None) for k in METHODS[s]]
TABLE = le.compare(PRED, pairs, N_BOOT)
extra = pd.DataFrame([dict(model=k, **v) for k, v in LEVELS.items()])
TABLE = TABLE.merge(extra, on="model", how="left")
TABLE["parameters"] = np.where(TABLE.level.notna(), PARAMS["total"], np.nan)
sec = SPEED[SPEED.split == "eval"].set_index("input_style").seconds_per_row
TABLE["seconds_per_row"] = TABLE.input_style.map(sec)
TABLE["gpu"] = np.where(TABLE.level.notna(), GPU, "")
PRED.to_parquet(RUN_DRIVE / "predictions.parquet", index=False)
TABLE.to_csv(RUN_DRIVE / "summary.csv", index=False)
show = ["model", "level", "train_rows", "auc", "log_loss", "brier", "reference", "auc_diff", "auc_low", "auc_high",
        "auc_verdict", "log_loss_diff", "ll_low", "ll_high", "ll_verdict", "trainable", "seconds_per_row"]
display(TABLE[[k for k in show if k in TABLE]].round(4))
"""), md("""
## 7. Takeaways
"""), code("""
lines = [f"# Step 9a1, {MODEL_ID}" + (" (QUICK)" if QUICK else ""), "",
         f"{len(EV):,} evaluation rows on {EV.decision_date.nunique()} days of 2023; probes trained on "
         f"{' / '.join(f'{n:,}' for n in SIZES)} rows. "
         f"{PARAMS['total']:,} parameters, {DTYPE}, {GPU}, canvas `{CANVAS}`.", ""]
t = TABLE.set_index("model")
for r in REFS:
    lines.append(f"- {r[6:]} (reference): AUC {t.auc[r]:.4f}, log loss {t.log_loss[r]:.4f}")
for s in STYLES:
    lines.append(f"- **{le.STYLE_LABEL[s]}** ({sec[s]:.2f} s per row, {SPEED[(SPEED.input_style == s) & (SPEED.split == 'eval')].tokens_per_row.iloc[0]:.0f} tokens):")
    for k in METHODS[s]:
        x = t.loc[f"{s}_{k}"]
        rows = f" ({x.train_rows:,.0f} training rows)" if len(SIZES) > 1 and x.train_rows > 0 else ""
        vs = (f"; vs {x.reference[6:]}: AUC {x.auc_diff:+.4f} [{x.auc_low:+.4f}, {x.auc_high:+.4f}] {x.auc_verdict}, "
              f"log loss {x.log_loss_diff:+.4f} [{x.ll_low:+.4f}, {x.ll_high:+.4f}] {x.ll_verdict}") if isinstance(x.get("reference"), str) else ""
        lines.append(f"  - {x.level}{rows}: AUC {x.auc:.4f}, log loss {x.log_loss:.4f}{vs}")
lines += ["", "`probe_9a2` keeps the epoch with the lowest log loss on the evaluation rows (Step 9a2's rule), so it is "
          "slightly optimistic; `probe` chooses nothing on them. Validation 2023 only; no test rows were read."]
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
