# MindFlow: the comparison experiments, in the order of the argument

Each step answers one question and motivates the next. All steps use the v4 bundle
(`alldata_bundle_v4.zip`), the same split (train 2016–2022, validation 2023, test 2024–2025) and, within a step,
identical rows for every model. Every model reports its parameter count (HGB: tree nodes).

| step | question | notebook | models |
|---|---|---|---|
| 1a | Is the Jiang–Kelly–Xiu daily chart signal there on our large caps? | `Step1a_Daily_JKX_CNN` | JKX CNN I5/I20 (5 seeds), HGB, reversal/momentum rules |
| 1b | Do pretrained models find it? | `Step1b_Daily_Pretrained` | frozen DINOv2-S / CLIP-B/16 / random ViT-S + probes on the JKX images; Chronos-2, TimesFM, Moirai 2, Kronos zero-shot; random-walk yardstick |
| 2a | On 5-minute charts, does any architecture predict direction? | `Step2a_Intraday_Direction_Models` | image CNN (± SPY panel), ResNet CNN, 1D CNN (± SPY), T2T-style ViT (± SPY), HGB (± SPY), rules |
| 2b | Do pretrained models predict 5-minute direction? | `Step2b_Intraday_Direction_Pretrained` | frozen encoders + probes, time-series foundation models, joined with 2a |
| 3a | Same models, volatility target: signal, and who wins? | `Step3a_Intraday_Volatility_Models` | as 2a |
| 3b | Pretrained models on volatility | `Step3b_Intraday_Volatility_Pretrained` | as 2b, joined with 3a |
| 4a | Add information to the picture until the image model reaches HGB; is the image still useful? | `Step4a_Add_Image_Information` | ladder: chart → + SPY panel → + fixed-scale EW volatility band → + MA → + 38 numbers; control: the 38 numbers alone (MLP) |
| 4b | Which of the 38 hand features matter? | `Step4b_Feature_Selection` | HGB: permutation importance, group drop / keep-only, forward selection (chosen on 2022, confirmed on 2023) |
| 5 | One figure, one parameter table | `Step5_Summary` | reads every step's newest run |
| 6a | Does market-regime information (VIX, multi-day realized vol) help HGB? | `Step6a_VIX_Regime` | HGB with and without regime features, same rows |
| 6b | Final model and the held-out test | `Step6b_Final_Model` | hybrid CNN (chart + EWSD band + 43 numbers) vs HGB 43, MLP 43; test 2024–2025 once |
| 6c | What is the volatility forecast worth? | `Step6c_Volatility_Use` | IC / ICIR, low-minus-high volatility long-short, volatility sizing |
| 6d | Can a model that sees only pictures reach the final model if the numbers are drawn into the picture? | `Step6d_Pure_Image` | CNN on chart + EWSD + fixed-scale strips (time of day, SPY volatility, volume, multi-day RV), with and without all 43 numbers drawn as bars; no numbers input; paired with 6b and 4a |
| 6g | Does the pure-image CNN overfit, and does stronger regularization help? | `Step6g_Regularization` | Step 6d's `pure_all` retrained with one change each: weight EMA (BatchNorm recomputed), Adam + L2, L1, AdamW (decoupled decay 10), dropout 0.75, two more seeds (seed ensemble `ens5`); eval-mode loss on a fixed training subset every epoch (generalization gap, learning curves); paired with 6d, 6b and HGB 43 |
| 7b | Can a much smaller model do as well? | `Step7b_Distillation` | small CNN, half-height CNN and numbers-only MLP students, trained on labels or distilled from the 6b final CNN; AUC, parameters, GPU speed |
| 7b+ | The same for the pure-image model | `Step7b_plus_Pure_Image_Distillation` | small, half-height and tiny pure-image CNN students distilled from the 6d `pure_all` CNN |
| 8a | What did the pure-image CNN learn? | `Step8a_Inside_Pure_CNN` | Fixed Step 6d models on 2023 pictures: region / time / number-strip occlusion, activation × weight and channel ablation, Grad-CAM and gradient × input, linear probing of the 43 numbers; no training |
| 9a1 | Does a general multimodal model read the same pictures? (LLaVA-OneVision) | `Step9a1_LLaVA` | The shared Step 9a rows (9,640 evaluation rows of 2023, nested training rows), 6d-style and 6b-style inputs with Step 9a2's prompt: zero-shot answer logits, probes on the frozen embedding, paired with the saved Step 6b / 6d scores |
| 9a1 LoRA | Does fine-tuning it with LoRA reach the CNN, and how does that depend on learning rate, rank and epochs? | `Step9a1_LLaVA_LoRA` | One run per setting on the shared Step 9a rows (50,000 training rows): adapters on the language model's attention, log loss and AUC on a fixed training subset, selection rows and the evaluation rows several times per epoch; the point is chosen on selection rows that are not evaluation rows, then paired with the Step 6b / 6d scores |

## Running on Colab

1. Drive folder `Colab Notebooks/EC/Project/Demo/MindFlow/` holds `alldata_bundle_v4.zip`, the `code/` folder and the
   notebooks. Runs are written to `MindFlow/runs/<step>/<RUN_ID>/`.
2. Run the notebooks in order (1a → 5). A later step finds the newest finished run of the step it compares with;
   set its `REFERENCE_RUN` / `STEP1A_RUN` to pin one.
3. Each notebook has `QUICK = True` for a short first pass and resumes after a disconnect when `RUN_ID` is set to the
   printed id. Notebooks in one runtime share the unpacked bundle.
4. The held-out test section of each notebook is run once, at the end (`RUN_TEST = True`).

## Code (`code/`)

- `chartcnn/` 5-minute data, labels, image/1D CNNs, T2T-style ViT, HGB baselines, the horizon × target grid
- `daily_jkx.py` daily bars, JKX images and CNN
- `daily_pretrained.py` frozen encoders + probes and foundation models on the daily rows of Step 1a
- `frozen_probe.py` frozen DINOv2 / CLIP encoders and probes on 5-minute charts
- `pretrained_ts.py`, `tsfm_compare/` time-series foundation models (zero-shot), contexts and scores
- `indicator_cnn.py` chart variants (MA, EW volatility band), hybrid CNN + feature MLP, the features-only control
- `feature_select.py` HGB feature selection
- `pure_image.py` pure-image pictures (the numbers drawn on fixed scales) and their CNN (Step 6d)
- `regularize.py` regularization variants of the pure-image CNN, eval-mode training loss, generalization gap (Step 6g); on a CPU node (no GPU) `--set ALLOW_CPU=True` finishes sections 5-8 of a run whose variants are all trained
- `distill.py`, `pure_distill.py` knowledge distillation into small students (Steps 7b, 7b+)
- `efficiency.py` parameter size and GPU speed measurement used by Steps 7b and 7b+
- `inside_cnn.py` what the pure-image CNN uses: occlusion, activation × weight, saliency, probing (Step 8a)
- `llava_eval.py` LLaVA-OneVision on the shared Step 9a rows: inputs, one-pass scoring, probes, paired comparison (Step 9a1); `tools/make_llm_rows.py` makes the shared rows; outside Colab (HPC) run the notebook with `python MindFlow/tools/run_notebook.py <home> Step9a1_LLaVA --set 'MODEL="7b"' --set QUICK=False` (add `--set 'TRAIN_SIZES=[2000, 10000, 50000]'` for probes on several nested training sizes from one scoring pass)
- `llava_lora.py` LoRA adapters for LLaVA-OneVision (written here, no `peft`), resumable training with a saved learning curve (Step 9a1 LoRA); one setting per run, e.g. `python MindFlow/tools/run_notebook.py <home> Step9a1_LLaVA_LoRA --set QUICK=False --set LR=1e-4 --set RANK=8`; after a time limit add `--set 'RUN_ID="<the run id>"'` to continue at the last saved step (also with a larger `EPOCHS`)
- `mindflow.py` shared setup, run discovery, parameter tables, summary figure

## Repository QA

```
python MindFlow/tools/build_notebooks.py               # writes the notebooks into MindFlow/
python MindFlow/tools/smoke.py MindFlow <work dir>      # runs all of them on a tiny synthetic bundle
```
The smoke run uses untrained tiny encoders and the random-walk forecaster only, so it needs no downloads.
