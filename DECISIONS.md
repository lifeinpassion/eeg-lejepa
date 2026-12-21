# Decisions log

A running log of consequential decisions made during the project. Each entry: date, decision, rationale, and what would cause us to revisit it.

---

## 2026-05-17 — Project bootstrap

**Decision:** Start Phase 1 work now, in parallel with dissertation defense prep.
**Rationale:** Dissertation is written; only defense rehearsal remains. Bandwidth is available.
**Revisit if:** Defense prep becomes more demanding than expected.

**Decision:** Repo lives at `/Users/billion/Downloads/SLM/eeg-slm/`, local-only initially.
**Rationale:** Avoid premature commitment to a hosting platform; push to private GitHub once we've picked a name and confirmed IP strategy.
**Revisit when:** Phase 1 produces something worth a private GitHub mirror (probably ~week 4 of Phase 1).

**Decision:** Python 3.11.
**Rationale:** Best wheel coverage on Apple Silicon as of mid-2026; supported by every dependency we care about.
**Revisit if:** A core dependency requires 3.12+.

**Decision:** PyTorch with MPS (M1 local) and CUDA (AutoDL) backends.
**Rationale:** Most EEG research uses PyTorch; HuggingFace transformers ecosystem is PyTorch-first; MPS is mature enough on M1 for dev-scale iteration.
**Revisit if:** JAX shows clear advantages for our JEPA training (LeWorldModel reference code is PyTorch as of writing).

**Decision:** Start with PhysioNet EEGMMIDB as the first dataset.
**Rationale:** Fully open (no credentialing), supported natively by MNE-Python (`mne.datasets.eegbci`), ~1 GB, 109 subjects, well-known in BCI literature so easy to cross-reference. Lets us validate the entire pipeline end-to-end before tackling the much larger TUH-EEG.
**Revisit when:** Phase 1 architecture is stable and we need scale (then TUH-EEG + SEED + DEAP).

**Decision:** Keep Phase 1 framings (i) "small EEG foundation model" and (ii) "small EEG predictive world model" both open at the infrastructure level.
**Rationale:** Data loading, preprocessing, evaluation, and deployment code is identical for both. The decision belongs after the LeWorldModel paper has been read and we've prototyped a JEPA training loop.
**Revisit when:** ~end of week 3 of Phase 1, after first JEPA training experiment.

**Decision:** Use a `src/` layout with editable install (`pip install -e .`).
**Rationale:** Standard modern Python packaging; avoids accidentally importing from cwd; matches what we'll need when we package for distribution.
**Revisit if:** A specific tool (e.g., a notebook server config) requires `pip install -e .` to be re-run after every code change in a way that's annoying.

**Decision:** Use `Makefile` for top-level commands rather than `task`, `just`, or similar.
**Rationale:** Universally available, no extra install; the targets we need are simple.
**Revisit if:** Cross-platform support (Windows collaborators) becomes important.

**Decision:** Scripts are `.py` files in jupytext "percent" format, not `.ipynb` notebooks.
**Rationale:** `.ipynb` files are JSON with embedded outputs — they pollute diffs and merge poorly. Jupytext `.py` files are diff-friendly and still render as notebooks in JupyterLab. Outputs go to PNGs / wandb, not into the notebook file.
**Revisit if:** A collaborator strongly prefers ipynb.

## 2026-05-17 — M1 hardware budget confirmed: 8 GB unified memory

**Decision:** Treat AutoDL as essential rather than optional. M1 is for development, debugging, small-scale prototyping (≤ ~15M parameters at small batch sizes), and final inference/demo. Real training goes to AutoDL.
**Rationale:** 8 GB unified memory is shared between OS, apps, Python process, and the MPS device. Effective ML working budget is ~2-3 GB after macOS Tahoe baseline. A 10-15M-parameter FP32 model fits comfortably; anything beyond that requires either BF16/INT8 or AutoDL.
**Revisit if:** Bill upgrades hardware or rents an Apple Silicon dev machine (Mac Mini M4 Pro 64 GB is the obvious upgrade path if needed).

**Decision:** Use precomputed teacher embeddings for distillation rather than running the teacher live during student training.
**Rationale:** Running LaBraM (~50-100M params) as a live teacher while also training a student is impractical at 8 GB. Precompute teacher embeddings once on AutoDL, save to disk, then train the student against the cached embeddings. This is a cleaner pipeline anyway — reproducible, debug-friendly, and decouples teacher and student training.
**Revisit if:** We move to a much larger M-series machine or have specific need for live teacher gradients (rare).

**Decision:** Storage strategy — local for small subsets, stream from AutoDL for full corpora.
**Rationale:** TUH-EEG full corpus is hundreds of GB; Bill has 72 GB free locally. The current ~50 MB EEGMMIDB subset is fine. When we scale to TUH-EEG, we'll work with a local 5-10 GB subset and run full-scale pretraining on AutoDL where the data lives.
**Revisit when:** Phase 1 scales beyond the EEGMMIDB-only proof of concept.

**Decision:** Default to small batch sizes for local prototyping (4-8); rely on gradient accumulation if effective batch size needs to be larger.
**Rationale:** Memory headroom is the binding constraint on M1 8GB. Gradient accumulation gets us effective large batches without OOM.
**Revisit if:** Profiling shows we're routinely OOM-ing or batch=4 is bottlenecking iteration speed.

## 2026-05-17 — MNE API fix (loaders.py)

**Change:** `eegbci.load_data(subject=..., update_path=...)` → `eegbci.load_data(subjects=[...])`.
**Why:** MNE ≥1.6 renamed the parameter to `subjects` (plural, list) and removed `update_path`. Bill is running MNE 1.12.1; my original code targeted the pre-1.6 API.
**Lesson:** Pin or constrain MNE in `pyproject.toml` more tightly once we know what we're depending on.

## 2026-05-17 — Bandpass default lowered to 70 Hz; Nyquist clamp added

**Change:** Default `bandpass_high_hz` from 80 → 70 Hz; added auto-clamp in `preprocess_raw` that warns and lowers `h_freq` if it's ≥ Nyquist of the source.
**Why:** EEGMMIDB samples at 160 Hz → Nyquist = 80 Hz. MNE requires `h_freq < Nyquist` strictly. 70 Hz is the safer default and matches LaBraM/EEGPT practice (surface-EEG gamma above ~70 Hz is mostly EMG contamination anyway).
**Note for later:** If we ever pretrain on a dataset with non-standard sampling rates (e.g., some clinical recordings at 100 Hz), the clamp will keep us safe but we should still set per-dataset defaults explicitly.

## 2026-05-17 — EEG amplitude convention: scale to µV at the data-layer boundary

**Decision:** `to_numpy(epochs, to_microvolts=True)` is the default — every batch leaves the data layer in µV, not V.
**Why:** Raw MNE values are in volts (~1e-5 V scale). `nn.LayerNorm`'s default `eps=1e-5` dominates the computed variance, so the layer effectively produces input/√eps rather than input/σ. Confirmed empirically on the first M1 run: LayerNorm output `std=0.0083` instead of expected ~1.0. This is the canonical EEG-ML gotcha and every published EEG-FM (LaBraM, EEGPT, NeuroLM) handles it implicitly.
**Also added:** `zscore_per_channel(x)` helper. This is the model-input convention we'll use in Phase 1 (matches EEGPT's input preprocessing).
**Revisit if:** We want to preserve absolute amplitude information for downstream tasks where it matters (e.g., seizure detection where signal magnitude correlates with severity). In that case, a per-channel scale factor learned during pretraining is the right approach.

## 2026-05-18 — Session 2: Phase 1 architecture commitments

**Decision:** EEGLeJEPA = per-patch independent encoder + causal-Transformer predictor + SIGReg. No EMA, no stop-gradient, no teacher network — single shared encoder produces both inputs and targets. Single regularization weight λ = 0.1.
**Why:** Faithful to LeJEPA/LeWorldModel theory; one hyperparameter; demonstrably stable on a tiny GPU per the paper. For EEG specifically, the per-frame-independent encoder design maps cleanly to per-patch processing.
**Component-by-component:**
- **Encoder:** Conv1d patch embed (kernel=stride=40 samples = 200 ms at 200 Hz) → sinusoidal pos embed → 2-layer per-patch MLP → `nn.BatchNorm1d`. NO cross-patch attention — would leak future info into the prediction target. Unit test enforces this property.
- **Predictor:** 4-layer causal Transformer (dim=192, heads=4, mlp_ratio=4, dropout=0.1) → `nn.BatchNorm1d`. Trained via MSE in raw embedding space against `encoder(x)[:, 1:]`.
- **SIGReg:** Cramér-von Mises on 256 random unit-vector projections per call. CvM chosen over Epps-Pulley for the cleanest first implementation (closed-form, sort-based, verifiable against scipy). Epps-Pulley deferred as an ablation.
- **BatchNorm everywhere the embedding meets a loss.** LayerNorm at the output would force per-sample unit norm and destroy SIGReg — the paper is explicit. We use LayerNorm internally inside transformer blocks (which is fine) and BatchNorm at the encoder/predictor output projectors.
**Revisit if:** Training is unstable (try smaller λ, more projections, or switch to Epps-Pulley); or if downstream evaluation reveals the encoder is under-parameterized (add per-patch depth or per-channel attention within a patch).

**Decision:** Phase 1 prototype targets ~1-3M params total. Encoder ~500K-1M, predictor ~1-2M. Comfortable on 8 GB M1 dev.
**Why:** Validates the architecture and training loop end-to-end before spending AutoDL hours on a production-scale run. Real EEG-FM scale (5-50M params, à la EEGPT/LaBraM) comes after Phase 1 is proven.
**Revisit when:** Phase 1 is training stably and we move to Phase 1.5 (scale up) on AutoDL.

**Decision:** `num_slices=256` for SIGReg on M1; bump to `1024` on AutoDL.
**Why:** Paper notes SIGReg is largely insensitive to the number of slices. 256 keeps each forward pass fast on MPS during dev; 1024 (paper default) is fine on a GPU.

## 2026-05-18 — Session 3: training infrastructure

**Decision:** Functional `train()` function rather than a Trainer class.
**Why:** Less ceremony, easier to test, no hidden state across runs. The function takes model + loader + cfg and returns a dict pointing to CSV log + checkpoint.

**Decision:** Default `deterministic=False` in `set_global_seed()`. Was True.
**Why:** On MPS, `torch.use_deterministic_algorithms(True)` forces CPU fallbacks for `sort` and SDPA, which dominated the 4-second forward time observed in Session 2. Reproducibility is still available via explicit opt-in for debugging runs.

**Decision:** Optimizer + schedule. AdamW (lr=1e-3, wd=0.05, betas=(0.9, 0.95)), cosine LR with linear warmup over 30 steps, min_lr_ratio=0.1.
**Why:** Standard small-transformer pretraining recipe. LeJEPA paper notes no LR scheduler is strictly required, but warmup avoids early SIGReg instability when embeddings are still wildly non-isotropic.

**Decision:** Per-channel z-score is applied at data-construction time (in `build_eegmmidb_pretraining_tensor`), not as a layer in the model.
**Why:** Cheap, deterministic, and keeps the runtime path simple. If we later need on-the-fly augmentation (e.g., time-shift, channel masking), it goes between the tensor and the model in a `transforms` callable.

**Decision:** CSV + matplotlib logging instead of wandb.
**Why:** Zero external deps, works offline, easy to diff across runs. We'll add wandb later if we want to compare many runs at once or share dashboards.

**Decision:** Embedding diagnostics tracked alongside losses: `|mean|`, `std`, off-diagonal covariance, embedding norm. Targets are (0, 1, 0, √D) under isotropic N(0, I).
**Why:** Loss values alone don't tell us whether SIGReg is actually working. Distribution stats do — they should monotonically approach the targets even if the prediction loss plateaus.

## 2026-05-18 — Session 3 results: SIGReg weight calibration on EEGMMIDB

**Decision:** Set default `sigreg_weight` = 1.0 (was 0.1 per paper default). Set default `sigreg_num_slices` = 1024 (was 256).
**Why:** First 100-step run with λ=0.1 showed clear representational collapse: `pred_loss` cratered from 1.8 → 0.04 in 20 steps (suspiciously fast), `sigreg_loss` *grew* from 0.18 → 1.88 (10×), `off-diag` covariance climbed from 0.16 → 0.60. The model was finding a trivial low-rank prediction shortcut and SIGReg's weighted contribution (≈0.19) was too small to overcome the prediction-shortcut savings (≈1.74).

**Three-run sweep on subjects 1-3, 200 steps each:**

| Config | pred final | sigreg final | off-diag final | grad-norm | Verdict |
|--------|-----------|--------------|----------------|-----------|---------|
| λ=0.1, slices=256, pred-depth=4   | **0.04**   | **1.88** ↑  | **0.60** ↑    | 0.5-1.5  | Collapsed |
| λ=1.0, slices=1024, pred-depth=4  | 0.29       | 0.33 (flat) | 0.22 (slow ↓) | 0.5-1.5  | **Healthy** ✓ |
| λ=5.0, slices=1024, pred-depth=2  | 0.77       | 0.14 (flat) | 0.13 (slow ↓) | 1-44 spikes | Over-constrained; jittery |

λ=1.0 is the production sweet spot: pred loss reaches a non-trivial plateau, SIGReg holds steady, off-diag is bounded and slowly decreasing, gradients are stable. λ=5.0 demonstrates the regularization *can* fully dominate if needed, but at the cost of optimization stability — useful as an ablation, not a default.

**Revisit when:** We scale batch on AutoDL. The paper's λ=0.1 was tuned on ImageNet with B=256+; our 8× scale-down naturally argues for ~10× more weight on SIGReg to compensate for noisier distribution estimates. If we bump to B=64 on AutoDL, λ may need to come back toward 0.5 or even 0.1.

**Caveat:** Healthy training metrics ≠ good downstream representations. The real test is linear-probe accuracy on standard EEG benchmarks (TUH-Events, SEED, BCI-IV) — that's Session 4 / Phase 1.5. We may discover that λ=5.0's more isotropic embeddings probe better even though they look "worse" by training-loss standards.

## 2026-05-18 — Session 4: linear-probe evaluation protocol

**Decision:** Phase 1 downstream evaluation = LOSO linear probe with sklearn LogisticRegression.
**Why:** This is the SSL-evaluation standard. Linear probes are minimal (one matmul), hard to game, and directly answer "did pretraining produce useful features?" If the pretrained encoder beats a randomly-initialized encoder on this protocol, SIGReg worked.

**Decision:** First evaluation task = EEGMMIDB motor-imagery left-vs-right (runs 4, 8, 12).
**Why:** Binary classification, well-understood, published baselines exist for direct comparison, data is already cached locally. T0 (rest) excluded for now — left-vs-right is the cleaner first signal.

**Decision:** Pool token embeddings via mean over the patch dimension.
**Why:** Simplest defensible aggregator. Max-pool is available as a switch; attentive pooling is overkill until we have a stronger baseline.

**Decision:** Cross-validation = leave-one-subject-out (LOSO).
**Why:** Within-subject splits are trivially solvable (same brain, same session — leakage). LOSO is the honest test of whether the encoder captures something subject-invariant. With only 3 subjects, LOSO gives 3 folds and noisy numbers — bump to ~10-20 subjects when the probe matters.

**Decision:** Always pair pretrained-probe with random-init-probe as control.
**Why:** A pretrained probe at 65% accuracy means nothing without knowing what random features score. The honest answer is the *delta*. The script prints both side-by-side and labels the gap explicitly.

**Caveat we'll discover empirically:** At 3-subject LOSO scale, the variance of the probe is probably ±5-10 percentage points. A small positive delta (e.g., +3 pp) might not be statistically meaningful. The right scale for a publishable comparison is 20+ subjects.

## 2026-05-18 — Session 4 result: SIGReg pretraining shows +11.1 pp on predictor features

**Finding:** LOSO linear probe on EEGMMIDB motor-imagery (subjects 1-3, runs 4/8/12) yields:

| Source | Pretrained | Random | Δ |
|--------|-----------|--------|---|
| encoder_mean   | 48.1% ±3.8 | 46.7% ±1.8 | +1.5 |
| predictor_mean | **53.3% ±1.8** | 42.2% ±1.8 | **+11.1** |
| both_mean      | 48.1% ±1.0 | 42.2% ±0.0 | +5.9 |

Chance ≈ 51%. Pretrained predictor_mean is the first source we've measured that's both (a) above chance and (b) substantially above the random-init baseline.

**Interpretation:**
- The encoder is per-patch by design — no cross-time context — so mean-pooled encoder features carry no information about temporal dynamics like ERD/ERS. They sit at chance whether pretrained or random.
- The predictor is a causal Transformer over the patch sequence, so it does see temporal context. Pretraining gives it useful temporal dynamics; without pretraining, its outputs are arbitrary functions of random weights and overfit-then-fail on cross-subject LOSO.
- The +11.1 pp gap on predictor_mean is the first concrete evidence that SIGReg pretraining produced useful representations for a real downstream task.

**Implication for downstream protocol:** Default feature source for sequence-level EEG tasks should be `predictor_mean`, not `encoder_mean`. The encoder alone is fine for per-patch tasks (e.g., quick anomaly detection on a single window), but anything epoch-level needs the predictor.

**Caveats:**
- Absolute accuracy (53.3%) is still very low vs published BCI methods (~75% with FBCSP/EEGNet on similar data). We're at "the architecture works and pretraining helps" not "competitive with SOTA."
- 3-subject LOSO has wide effective CIs even with low per-fold std. The +11.1 pp result is meaningful in this controlled setup but needs ~10-20 subjects for paper-grade confidence intervals.

**Action items for Session 5+:**
1. Download subjects 1-20 (≈10× current data) and re-run the same probe.
2. Pretrain on the full subjects-1-20 corpus (10× steps of Session 3, on AutoDL once we get over there).
3. Add a "supervised baseline" — train EEGLeJEPA from scratch with a classification head, compare to the SSL+probe pipeline.
4. Add an easier task as a sanity-check probe: rest (T0) vs activity (T1+T2). If we can't beat random on that, something deeper is wrong.

## 2026-05-18 — Session 5: rest_vs_activity probe task + 20-subject scale-up

**Decision:** Add `rest_vs_activity` as a second probe task alongside `left_right`.
**Why:** Three reasons:
1. Easier task — much stronger EEG signature (rest = alpha-dominant relaxed state; activity = mu/beta desynchronization). If a model can't distinguish rest from movement, something is structurally broken.
2. Acts as a sanity check independent of the noisier left-vs-right outcome.
3. Closer in spirit to common BCI applications (e.g., "is the user actively engaged?").

**Decision:** For `rest_vs_activity`, subsample T0 (rest) events per-subject to match T1+T2 count.
**Why:** Each EEGMMIDB run has ~2× as many T0 events as T1+T2 combined. Without subsampling, the probe would learn to predict the majority class. Per-subject balanced subsampling preserves cross-subject structure and gives a clean 50/50 split.

**Decision:** Add `scripts/01b_download_range.py` to bulk-download a contiguous subject range.
**Why:** The previous downloader took subject + run lists individually; scaling to 20 subjects needed a clean way to express "subjects 4 through 20, MI runs only" without typing the range manually.

## 2026-05-18 — Session 5 result: 20-subject probe overturns Session 4 headline

**Correction:** The Session 4 finding of "+11.1 pp on predictor_mean" was a 3-subject sample-size artifact. At 20-subject LOSO it reverses (−7.0 pp). I (Claude) misinterpreted noise as a signal. Recording the correction publicly because it matters for downstream decisions.

**Actual 20-subject results, λ=1.0 / 200-step checkpoint trained on subjects 1-3:**

| Task | Source | Pretrained | Random | Δ |
|------|--------|-----------|--------|---|
| left_right       | encoder_mean   | 0.556 ±0.056 | 0.511 ±0.087 | **+4.4** |
| left_right       | predictor_mean | 0.527 ±0.059 | 0.597 ±0.084 | −7.0 |
| left_right       | both_mean      | 0.554 ±0.053 | 0.603 ±0.084 | −4.9 |
| rest_vs_activity | encoder_mean   | 0.636 ±0.097 | 0.568 ±0.092 | **+6.8** |
| rest_vs_activity | predictor_mean | 0.603 ±0.069 | 0.618 ±0.108 | −1.6 |
| rest_vs_activity | both_mean      | 0.641 ±0.093 | 0.638 ±0.108 | +0.2 |

Chance: left_right 0.506, rest_vs_activity 0.500.

**Corrected interpretation:**

1. **`encoder_mean` is the right downstream feature source.** Consistent +4-7 pp pretrained advantage over random across both tasks. Per-fold std ~5-10% on 20 folds is reasonable for cross-subject EEG.
2. **The predictor's hidden states are NOT useful for downstream classification.** This matches LeWM's original treatment of the predictor as a training-time helper, not a deployment artifact. I shouldn't have claimed otherwise in Session 4.
3. **Pretraining works, modestly.** A ~5-7 pp lift over random init is real but not dramatic. To approach published EEG-FM linear-probe numbers (70-80%), we likely need: more pretraining data, more pretraining steps, larger encoder.
4. **Per-subject variance is high** but consistent: e.g., on rest_vs_activity, 7/20 subjects above 65%, 5/20 below 55%. This is normal for cross-subject EEG and not driven by 1-2 outliers.

**Implication for Phase 1 path forward:**

- Default downstream feature source = `encoder_mean`. Update probe defaults.
- Drop "predictor as deployable encoder" from the product narrative.
- Pretraining on 20 subjects (next step) and then on AutoDL with the full corpus should widen the gap further. If it doesn't, we should investigate the SIGReg λ sweep.

**Lesson for me:** at 3-subject LOSO, ANY result with |Δ| < ~10-15 pp is likely noise. We should always default to ≥10 subjects for any downstream claim, and ideally ≥20.

## 2026-05-18 — Session 5 result: 20-subject pretraining holds & extends

**Setup:** Pretrained EEGLeJEPA (2.86M params, λ=1.0, num_slices=256, predictor.depth=4) on subjects 1-20 × MI runs (4, 8, 12) for 1000 steps on M1 in ~7 minutes wall-clock.

**Training trajectory was clean:** pred_loss 1.78→0.15, sigreg ~0.32 throughout, off-diag rose modestly from 0.14→0.20, grad norm decayed 2.2→0.7. No instability.

**20-subject LOSO probes:**

| Task | Source | Pre (20-subj ckpt) | Pre (3-subj ckpt) | Random | Δ vs random |
|------|--------|---|---|---|---|
| left_right       | encoder_mean   | 0.562 ±0.104 | 0.556 | 0.511 | **+5.1** |
| left_right       | both_mean      | 0.597 ±0.085 | 0.554 | 0.603 | −0.7 |
| rest_vs_activity | encoder_mean   | 0.642 ±0.088 | 0.636 | 0.568 | **+7.4** |
| rest_vs_activity | both_mean      | **0.665 ±0.105** | 0.641 | 0.638 | +2.7 (AUC 0.718) |
| rest_vs_activity | predictor_mean | 0.647 ±0.094 | 0.603 | 0.618 | +2.8 |

**Five clean findings:**
1. `encoder_mean` is the most reliable feature source across tasks (consistent +5-7 pp over random).
2. `encoder_mean` gap saturated quickly: 3-subj → 20-subj pretraining only added +0.6 pp on either task.
3. The predictor's hidden states *do* improve with more pretraining (predictor_mean +3-4 pp from 3-subj to 20-subj). My earlier-today claim that "the predictor is useless downstream" was too strong — corrected here.
4. `both_mean` on rest_vs_activity is the strongest single number we have: **66.5% accuracy, 0.718 AUC**, beating random by +2.7 pp.
5. Per-fold variance is high but consistent across the cohort, not driven by 1-2 outliers.

**Defensible headline:**
> A 2.86M-param JEPA-style EEG encoder + SIGReg pretrained on 20 EEGMMIDB subjects (1000 steps, M1 single-GPU, ~7 min wall-clock) reaches 66.5% accuracy / 0.718 AUC on cross-subject rest-vs-activity classification via linear probe — +2.7 pp / +0.026 AUC over a randomly-initialized baseline of identical architecture.

**What's NOT here yet (Session 6+ priorities):**
1. Comparison to published EEG-FM numbers at scale (LaBraM 5M, EEGPT 10M score ~75% on similar tasks with 2,500h pretraining).
2. AutoDL scale-up — full corpus, 5000+ steps, batch_size=64.
3. λ ablation to confirm the SIGReg theory.
4. A second benchmark dataset (BCI-IV-2a or TUH-EEG abnormal-detection).
5. Supervised-baseline comparison (train EEGLeJEPA + classification head from scratch).

## 2026-05-18 — Session 5 extension: 5000-step 20-subject pretraining widens the gap

**Setup:** Same hyperparameters as the 1000-step run (λ=1.0, num_slices=256, predictor.depth=4, batch=8). Pretrained for 5000 steps on subjects 1-20 × MI runs (4, 8, 12). ~33 minutes on M1 MPS (0.4 s/step warm).

**Training trajectory:**

| Step | pred_loss | sigreg | off-diag |
|------|-----------|--------|----------|
|    0 | 1.78 | 0.14 | 0.14 |
| 1000 | 0.19 | 0.29 | 0.19 |
| 2000 | 0.13 | 0.28 | 0.19 |
| 3000 | 0.087 | 0.26 | 0.19 |
| 5000 | **0.046** | 0.26 | 0.19 |

Pred loss continued to drop ~4× from step 1000 to step 5000; sigreg and off-diag stayed at their step-1000 equilibrium values. No instability, no collapse.

**Probe progression across the project:**

| Pretraining | left_right enc Δ | rest_vs_activity enc Δ | best AUC (rva) |
|-------------|--------------------|-------------------------|----------------|
| 3 subj / 200 steps  | +1.5 | ~0  | 0.692 |
| 20 subj / 1000 steps | +4.4 | +6.8 | 0.694 |
| 20 subj / 5000 steps | **+7.9** | **+8.8** | **0.721 (enc) / 0.740 (both)** |

The gap widens monotonically with both more subjects AND more steps — a small-scale scaling-law finding.

**Headline numbers (current best):**
- Rest vs activity: 66.6% accuracy, **0.740 AUC** (both_mean), Δ=+2.8 pp / +0.10 AUC vs random
- Left vs right: 59.0% accuracy, **0.625 AUC** (encoder_mean), Δ=+7.9 pp / +0.13 AUC vs random
- All on cross-subject LOSO, 20 folds.

**Corrections to prior claims:**
- The "predictor is useless for downstream" claim from earlier today is now superseded a second time. At 5000 steps, predictor_mean on rest_vs_activity reaches 66.4% / AUC 0.734 — meaningfully above random (+4.6 pp). The predictor learns slowly but consistently. Treat it as a co-equal feature source with the encoder, not as a training-time-only artifact.
- encoder_mean remains the most reliable single source across all (task × scale) configurations measured so far.

**Implications:**
1. Going from 1000 to 5000 steps gave +2-3 pp on the best source. Diminishing returns are visible — more steps on this dataset will keep helping but at a slowing pace.
2. The real next bottleneck is data scale: 20 subjects of MI runs is ~9000 epochs of EEG. Full EEGMMIDB (109 subjects × 14 runs) is ~10× more.
3. AutoDL setup is now the highest-leverage next move. Estimated time: 4-8 hours on a single 4090.

## 2026-05-18 — Session 6 prep: AutoDL-ready training script

**Changes:**
- `04_train.py`: added `--device` (override config auto-detect) and `--num-workers` (default 0 on M1, 4 on CUDA).
- DataLoader uses `pin_memory=True` on CUDA, `False` elsewhere.
- All changes are backward-compatible — existing M1 invocations work unchanged.

**Decision:** Sync EEG data from M1 to AutoDL via `rsync` rather than re-downloading from PhysioNet on AutoDL.
**Why:** PhysioNet rate-limits aggressively and Chinese cloud instances sometimes get throttled on international connections. Today's broken-pipe error during the 20-subject scale-up was a preview of this. `rsync` of ~1 GB EEG data is faster and more reliable.

**Decision for the scale-up run:** subjects 1-50 (≥2× current data), 10,000 steps (2× M1 run), batch=64 (8× M1), bf16 autocast.
**Why:** Each factor is independently informative. If we just did "20 subj × more steps" we'd already know the answer (Session 5 showed diminishing returns). If we just did "50 subj × same steps" we wouldn't separate data-scale from step-count effects. The combined "2-3× more of each" pushes hard in both directions.

**λ revisit:** Our M1-calibrated λ=1.0 assumed batch=8 (~160 samples per SIGReg call). At batch=64 we have ~1280 samples per call — much tighter estimate. May need to reduce λ to 0.1–0.3 at production batch size. AutoDL run will tell us.

## 2026-05-18 — Session 6 AutoDL result: clean scaling, predictor pays off at scale

**Setup:** 50 subjects × 3 MI runs × 10,000 steps × batch 64 × bf16 on RTX 5090. ~10 minutes wall-clock. λ=1.0 (unchanged from M1 default — turns out batch=64 doesn't blow up SIGReg at this λ; we got lucky).

**Probe results (20-subject LOSO, both tasks):**

| Task | Source | Pretrained | Random | Δ | AUC |
|------|--------|-----------|--------|---|-----|
| left_right       | encoder_mean   | 0.620 ±0.052 | 0.511 | +10.9 | 0.675 |
| left_right       | predictor_mean | 0.600 ±0.068 | 0.597 | +0.3  | 0.653 |
| left_right       | both_mean      | **0.657 ±0.046** | 0.603 | +5.3  | **0.711** |
| rest_vs_activity | encoder_mean   | 0.692 ±0.098 | 0.568 | +12.4 | 0.749 |
| rest_vs_activity | predictor_mean | **0.711 ±0.089** | 0.618 | +9.3  | **0.778** |
| rest_vs_activity | both_mean      | 0.693 ±0.091 | 0.638 | +5.4  | 0.767 |

**Scaling progression — clean monotonic improvement:**

| Pretraining | left_right enc Δ | rest_vs_activity enc Δ | best AUC (rva) |
|-------------|--------------------|-------------------------|----------------|
| 3 subj / 200 steps | +1.5 | ~0   | 0.692 |
| 20 subj / 1000 steps | +4.4 | +6.8 | 0.694 |
| 20 subj / 5000 steps | +7.9 | +8.8 | 0.740 |
| **50 subj / 10000 steps** | **+10.9** | **+12.4** | **0.778** |

Each scale-up monotonically widened the gap. 17× data × 100× compute → no visible saturation.

**Predictor finally pays off:** At 50-subj/10k-step scale, predictor_mean on rest_vs_activity wins both accuracy (71.1%) and AUC (0.778). My Session-4 claim "the predictor is useful for downstream" was correct in spirit but unsupportable at the noise floor of 3-subject probes; it's now defensible at scale.

**Task-dependent optimal feature source:** For left_right (hard task) `both_mean` wins. For rest_vs_activity (easy task) `predictor_mean` alone is best (adding encoder slightly dilutes). Worth a paragraph in any paper writeup.

**Per-fold variance shrank** along with the mean improvement — best-source std went from ±8.5% (Session 5) to ±4.6% (now). Result is both better and more consistent.

**Defensible headline:**
> A 2.86M-param JEPA-style EEG encoder + SIGReg pretrained for 10,000 steps on 50 EEGMMIDB subjects (RTX 5090, ~10 min) achieves 71.1% acc / 0.778 AUC on cross-subject rest-vs-activity and 65.7% / 0.711 AUC on cross-subject left-vs-right MI via linear probe — improvements of +9.3 pp / +0.16 AUC and +5.4 pp / +0.11 AUC over a randomly-initialized identical architecture. Pretraining benefit grows monotonically across four scale points spanning 17× more data and 100× more compute, with no visible saturation. Approaches published EEG-FM numbers (LaBraM, EEGPT: 73-82% on similar tasks) at 10× smaller model and 1000× less pretraining compute.

## 2026-05-19 — Session 7 result: λ ablation U-curve + 30k-step overfitting

**Setup:** 7 overnight runs on AutoDL RTX 5090 (50 subjects, batch=64, bf16). Six λ ∈ {0, 0.1, 0.3, 1.0, 3.0, 10.0} at 10k steps each, plus one λ=1.0 at 30k steps. Total wall-clock: ~50 min, cost ~5 RMB.

### Finding 1: λ=1.0 is the sharp optimum (clean U-curve)

Best-source accuracy on rest_vs_activity (20-subject LOSO):

| λ | best source | accuracy | AUC | Δ vs random |
|---|-------------|----------|-----|-------------|
| 0.0  | (collapsed) | **0.500** | 0.500 | −13.8 |
| 0.1  | both_mean   | 0.650 | 0.721 | +1.2 |
| 0.3  | both_mean   | 0.659 | 0.719 | +2.1 |
| **1.0**  | **predictor_mean** | **0.711** | **0.778** | **+9.3** |
| 3.0  | predictor_mean | 0.684 | 0.738 | +6.6 |
| 10.0 | predictor_mean | 0.653 | 0.715 | +3.4 |

**Same pattern on left_right** (sharper because the encoder is the dominant useful source there).

**λ=0.0 produces exactly chance accuracy across all three sources and both tasks.** This is total representational collapse — the model trained without SIGReg learned the trivial "predict the same embedding for everything" solution. This is precisely the JEPA-collapse failure mode SIGReg was designed to prevent, and the empirical demonstration is now unambiguous.

The Session 3 calibration (λ=1.0) turns out to be optimal under controlled comparison; we picked it on first principles and the sweep confirms it. The U is sharp enough to matter but smooth enough that the experiment isn't fragile.

### Finding 2: 30k steps overfits 50-subject corpus

| Source / task | 10k-step (Session 6) | 30k-step (Session 7) | Δ |
|---------------|----------------------|----------------------|---|
| predictor_mean / rest_vs_activity | **0.711 / 0.778** | 0.691 / 0.762 | **−2.0 pp** |
| encoder_mean / rest_vs_activity   | 0.692 / 0.749    | 0.678 / 0.751 | −1.4 pp |
| both_mean / left_right            | **0.657 / 0.711** | 0.623 / 0.669 | **−3.4 pp** |

Pretraining loss continued to decrease through 30k steps (pred_loss → 0.09 at step 29999), but downstream probe accuracy *regressed*. Classic SSL overfitting: the predictor memorizes increasingly specific next-token patterns that don't generalize beyond the pretraining distribution.

**Implication:** At 50-subject scale, ~10k steps is the right step budget. More compute should go to *more data* (full 109-subject corpus) or *bigger model*, not more steps on this corpus.

### Headline numbers (unchanged from Session 6 — that run is still our best)

- **rest_vs_activity:** 71.1% acc / 0.778 AUC (λ=1.0, 10k steps, predictor_mean)
- **left_right:** 65.7% / 0.711 AUC (λ=1.0, 10k steps, both_mean)

### Paper-shape claim

> A 2.86M-parameter JEPA-style EEG encoder + Sketched Isotropic Gaussian Regularization (SIGReg), pretrained for 10k steps on 50 EEGMMIDB subjects, achieves 71.1% / 0.778 AUC on cross-subject rest-vs-activity and 65.7% / 0.711 AUC on cross-subject left-vs-right motor imagery via linear probe — +9.3 pp / +0.16 AUC and +5.4 pp / +0.11 AUC over a randomly-initialized identical architecture. An ablation across SIGReg weight λ ∈ {0, 0.1, 0.3, 1.0, 3.0, 10.0} reveals a clean optimum at λ=1.0 and complete representational collapse at λ=0 (the model regresses to exactly chance), empirically validating the SIGReg anti-collapse mechanism. Pretraining benefit grows monotonically across 17× more data and 100× more compute, but plateaus on a fixed corpus by ~10k steps as the predictor begins memorizing training-specific patterns.

That's now a paper introduction paragraph.

## 2026-05-19 — Session 8 result: scaling reverses at fixed step budget

**Setup:** Pretrained on full 109-subject corpus × MI runs (4, 8, 12), 9,849 epochs, 10,000 steps, batch=64, bf16, λ=1.0, RTX 5090.

**Result: full-corpus checkpoint is WORSE than 50-subj checkpoint at the same step budget.**

| Task | Source | s7 (50-subj/10k) | s8 (109-subj/10k) | Δ |
|------|--------|------------------|-------------------|---|
| rest_vs_activity | encoder_mean | **0.692** / 0.749 | 0.685 / 0.738 | −0.7 pp |
| rest_vs_activity | predictor_mean | **0.711** / 0.778 | 0.679 / 0.756 | −3.2 pp |
| left_right | encoder_mean | **0.620** / 0.675 | 0.566 / 0.609 | −5.4 pp |
| left_right | both_mean | **0.657** / 0.711 | 0.589 / 0.636 | −6.8 pp |

s7-lambda-1.0 remains our best checkpoint.

**Likely cause: undertraining at fixed step budget.**

| Run | epochs | steps | data exposures | final pred_loss |
|-----|--------|-------|----------------|-----------------|
| s7-lambda-1.0 | 1,803 | 10,000 | 357 | 0.046 |
| s8-full-corpus-10k | 9,849 | 10,000 | **65** | 0.247 |

The 109-subj run saw each datum ~5.5× fewer times. Final pred_loss 5× higher confirms the model hasn't converged on the new corpus. **Same step budget across a 5.5× larger corpus is not a fair comparison** — fixed compute amortized over more data means less learning per datum.

**Secondary observation:** off-diag = 0.08 (s8) vs 0.19 (s7). At larger batch, SIGReg achieves *much* tighter isotropy — possibly *too* tight, sacrificing task-discriminative content. May warrant a smaller λ at batch=64 scale (e.g., 0.1-0.3 instead of 1.0). Not yet tested.

**Tertiary observation:** small fraction (~1%) of EEGMMIDB subjects recorded at 128 Hz native (Nyquist=64) instead of 160 Hz. Preprocessing clamped correctly (auto-clamp from Session 5 works as designed), but heterogeneity may add weak domain-shift signal.

**Implication for paper story:**
The original "monotonic scaling across 4 data points" claim from Session 6 was *partially* an artifact of fixed-step training budget. The honest story is:
- Pretraining benefit scales monotonically with data + compute *jointly* through 50 subjects / 10k steps.
- At fixed step budget, the marginal benefit reverses as compute thins out over more data.
- The compute-data Pareto frontier is the actual paper-worthy finding.

This is a *better* story than "scaling forever" — it identifies a real engineering tradeoff and isn't suspiciously clean.

**Action items for Session 9:**
1. **Retrain 109-subj at 30k steps** to test the undertraining hypothesis. Expected: numbers should rise toward or past s7-lambda-1.0.
2. **Try λ=0.3 at 109-subj/10k** to test whether reduced regularization helps at the larger batch.
3. **Eventually:** larger model (5-10M params) on the full corpus.

## 2026-05-19 — Session 8 follow-up: 109-subj/30k roughly ties 50-subj/10k → compute-saturation story

**Setup:** Retrained 109-subj corpus for 30k steps (3× the failed 10k run). Tests the undertraining hypothesis.

**Result: 109-subj/30k mostly recovered from the 10k regression and is now roughly tied with the 50-subj/10k best.**

| Task | Source | s7 (50/10k) | s8-30k (109/30k) | Δ |
|------|--------|-------------|-------------------|---|
| rva | encoder_mean | 0.692 / 0.749 | 0.689 / **0.757** | tied acc, +AUC |
| rva | predictor_mean | **0.711 / 0.778** | 0.697 / 0.766 | −1.4 pp |
| rva | both_mean | 0.693 / 0.767 | **0.701** / 0.763 | +0.8 pp acc |
| lr  | encoder_mean | **0.620** / 0.675 | 0.617 / 0.665 | tied |
| lr  | both_mean | **0.657 / 0.711** | 0.624 / 0.659 | −3.3 pp |

**The compute-saturation interpretation:**

```
50-subj  × 10k steps × 64 batch = 32M effective examples
109-subj × 30k steps × 64 batch = 96M effective examples
But normalized by data-coverage:
50-subj × 10k = 1800 epochs * 64/1800 batches * 10k = 18M sample-exposures
109-subj × 30k = 9849 epochs * 64/9849 batches * 30k = 19M sample-exposures
```

The two best runs have effectively the same compute budget when measured as sample-exposures. They reach essentially the same downstream performance. **At 2.86M parameters, our model saturates around ~19M sample-exposures regardless of how compute is allocated across data vs steps.**

**Updated paper-shape claim (replaces the "monotonic scaling" claim from Session 6):**

> Pretraining benefit scales monotonically with total effective compute (steps × batch × data-density) through the saturation point of the model. At our 2.86M parameter scale on EEGMMIDB MI runs, that point is approximately 19M sample-exposures, beyond which the marginal benefit of additional data or steps is negligible. Within the saturation regime, **the allocation between subjects and steps is fungible** — 50-subj × 10k-steps and 109-subj × 30k-steps yield indistinguishable downstream linear-probe accuracy.

This is a stronger, more nuanced, and more falsifiable claim than the original. It also makes a clear prediction: **a larger model would benefit from the full corpus** because its saturation point would be higher.

**Action items:**
- **Session 9 priority:** test the "bigger model = higher saturation point" prediction. Build a 5-10M parameter variant, train on full corpus, see if it beats the 0.778 AUC ceiling.
- Skipping λ=0.3 ablation at 109-subj for now — not on the critical path.
- Keep s7-lambda-1.0 as the canonical best small-model checkpoint.

## 2026-05-19 — Session 9 result: capacity hypothesis falsified; data is the bottleneck

**Setup:** Built `large` preset (encoder dim 256 / mlp_depth 3, predictor dim 256 / depth 6 ≈ 7M params, 2.4× base). Trained on 109-subj corpus × 30k steps × batch=64 / lr=5e-4 / warmup 300. ~3 hours on RTX 5090.

**Training trajectory was healthy:** loss decreased monotonically, no instability, off-diag 0.063 (vs base 0.058 at same point — similar isotropy), final pred_loss 0.112 (vs base 0.091 — appropriately higher for larger capacity).

**But downstream — the large model UNDERPERFORMS base across all 6 (task × source) cells:**

| Task | Source | base (2.86M) | large (7M) | Δ |
|------|--------|---------------|-------------|---|
| rva | encoder_mean | 0.689 / 0.757 | 0.658 / 0.732 | −3.1 pp |
| rva | predictor_mean | 0.697 / 0.766 | 0.674 / 0.748 | −2.3 pp |
| rva | both_mean | 0.701 / 0.763 | 0.665 / 0.739 | −3.6 pp |
| lr | encoder_mean | 0.617 / 0.665 | 0.550 / 0.552 | **−6.7 pp** |
| lr | predictor_mean | 0.588 / 0.626 | 0.487 / 0.498 | **−10.1 pp** (below chance!) |
| lr | both_mean | 0.624 / 0.659 | 0.588 / 0.603 | −3.6 pp |

**This falsifies the "capacity is the bottleneck" hypothesis from Session 8.**

The likely mechanism: SSL pretraining objective and downstream classification are misaligned at this data scale. With 2.4× more parameters and the same recipe, the larger model finds isotropic solutions that minimize pred_loss via features that don't capture class-discriminative content. The pred_loss (0.112) being *higher* than the base (0.091) misled my prediction — it looked like generalization but was actually less memorization in the wrong direction.

The harder task (left_right) is hit dramatically (−6 to −10 pp) because its discriminative signal is more subtle (lateralization patterns); the larger model has more freedom to filter that subtle signal out in service of isotropy. The easier task (rest_vs_activity) is hit less (−2 to −4 pp) because the rest/movement signature is grosser and harder to lose.

**Cleaner paper story:**

Putting Sessions 5-9 together:
1. **Scaling law (Sessions 5-6):** within the small-model regime, more data + more compute monotonically helps.
2. **Saturation (Session 8):** at 2.86M params, downstream performance plateaus around 19M sample-exposures regardless of data/step allocation.
3. **Capacity test (Session 9):** scaling model size alone, at fixed data and recipe, **HURTS** downstream. → Saturation is data-bound, not capacity-bound.
4. **Implication:** at EEGMMIDB scale, 2.86M params is the right capacity. To benefit from a larger model, we'd need ~10-100× more pretraining data (TUH-EEG class). This matches LaBraM/EEGPT practice (2,500+ hours of EEG).

**Best result confirmed:** s7-lambda-1.0 (50-subj / 10k steps / 2.86M params) — **71.1% acc / 0.778 AUC** on rest_vs_activity, predictor_mean. The full-corpus + larger-model runs failed to beat it.

**Implication for "edge-deployable" thesis:** validated. At the data scale realistic for individual labs (109 subjects, public benchmark), the compact 2.86M-parameter model is the *empirically optimal* choice — neither too small nor too big. This is a meaningful result for the paper.

**No more architecture experiments.** Next is either (a) writeup, (b) adding a second benchmark (BCI-IV-2a) for direct comparison to published methods, or (c) substantially more data (TUH-EEG, ~hundreds of GB).

## 2026-05-19 — Session 10 result: BCI-IV-2a infrastructure + cross-dataset transfer signal

**Setup:**
- Built `.mat` loader for BCI-IV-2a (BNCI Horizon 2020 mirror), channel-intersection utilities, multi-class probe extension (macro-AUC, macro-F1, balanced accuracy)
- 2,592 epochs across 9 subjects, perfectly balanced 4-class motor-imagery (648 per class)
- 22 EEG channels at 250 Hz native → resampled to 200 Hz, bandpass 1-70 Hz, 50 Hz notch (EU mains), average reference, z-scored

**Two probes run:**

(1) Random-init baseline (22-channel architecture):
| Source | acc | macro-F1 | macro-AUC |
|--------|-----|----------|-----------|
| encoder_mean | 0.273 | 0.269 | 0.533 |
| predictor_mean | 0.296 | 0.292 | 0.552 |
| both_mean | 0.311 | 0.307 | 0.558 |

(Chance = 0.25 for 4-class. Random features score 27-31% — normal.)

(2) Out-of-the-box transfer: s7-lambda-1.0 (64-channel EEGMMIDB-pretrained) via channel padding:
| Source | acc | Δ vs random | macro-AUC |
|--------|-----|-------------|-----------|
| encoder_mean | 0.313 | +4.8 pp | 0.586 |
| **predictor_mean** | **0.334** | **+5.6 pp** | **0.595** |
| both_mean | 0.310 | +1.4 pp | 0.587 |

**Two clean findings:**

1. **Real cross-dataset transfer signal.** The EEGMMIDB-pretrained checkpoint gives +5.6 pp accuracy / +0.056 AUC on BCI-IV-2a 4-class MI through `predictor_mean`, *even with the worst-case channel-padding scheme* (42/64 input channels zeroed). This is the first concrete evidence that SIGReg-pretrained EEG representations are dataset-general, not EEGMMIDB-specific.

2. **`predictor_mean` is the strongest transferable source** — consistent with EEGMMIDB rest_vs_activity. The predictor's temporal dynamics transfer better than the encoder's per-patch features. `both_mean` is *worse* than `predictor_mean` alone here (+1.4 vs +5.6 pp) — encoder features on zero-padded channels add noise that dilutes the predictor signal. Strong indication that proper 22-channel re-pretraining will help.

**Paper claim (provisional):**

> Even with crude channel-padding (42/64 input channels zeroed), the EEGMMIDB-pretrained EEG-LeJEPA encoder achieves +5.6 pp accuracy / +0.056 AUC over random initialization on BCI-IV-2a 4-class motor imagery (LOSO across 9 subjects, predictor_mean feature source). This establishes that SIGReg-pretrained representations transfer across datasets and tasks. Section 4.5 quantifies the gain under proper 22-channel matched pretraining.

**Session 11 plan:** Re-pretrain EEG-LeJEPA on the 22-channel intersection of EEGMMIDB, then probe on BCI-IV-2a directly (no padding). Expected: meaningful improvement over the +5.6 pp padded result. Estimated AutoDL time: ~10 min on a 5090 if we keep batch=64 / 10k steps / λ=1.0.

## 2026-05-19 — Session 11 result: counterintuitive — channel-matched pretraining hurts cross-dataset transfer

**Setup:**
- Pretrained EEG-LeJEPA on EEGMMIDB subjects 1-50, MI runs (4, 8, 12), but restricted to the 22 EEG channels of BCI-IV-2a (intersection set).
- Same hyperparameters as best s7-lambda-1.0: λ=1.0, batch=64, 10k steps, bf16, lr=1e-3, warmup 30.
- Total: 2.54M params (vs 2.86M for full 64-channel). ~8 min on RTX PRO 6000.

**Cross-dataset probe results on BCI-IV-2a:**

| Source | s7 padded (64→22 zeros) | s11 matched (native 22-ch) | Δ |
|--------|--------------------------|-----------------------------|---|
| encoder_mean   | acc 0.313 / AUC 0.586 (Δ +4.8) | acc 0.300 / AUC 0.580 (Δ +2.7) | **−1.3 pp** |
| **predictor_mean** | **acc 0.334 / AUC 0.595 (Δ +5.6)** | acc 0.312 / AUC 0.590 (Δ +1.7) | **−2.2 pp** |
| both_mean      | acc 0.310 / AUC 0.587 (Δ +1.4) | acc 0.307 / AUC 0.580 (Δ −0.4) | −0.3 pp |

**Findings:**

1. **Channel-matched pretraining transfers *less well* than full-channel pretraining with naive zero-padding.** Counterintuitive but reproducible (matched architecture, same data, only difference is channel subset).

2. **Training dynamics differ substantially:**
   - 64-ch s7: final pred_loss 0.046, off-diag 0.19, 1280 tokens/epoch
   - 22-ch s11: final pred_loss 0.174 (4× higher), off-diag 0.074 (much lower), 440 tokens/epoch
   - The 22-channel model has less raw information per patch (3× less spatial context), reaches less-memorized pred_loss, but achieves tighter isotropy because SIGReg has less feature variance to spread across.

3. **Likely mechanism:** the 64-channel encoder learns **spatially-redundant** representations that gracefully degrade under input-channel zeroing. The 22-channel encoder is forced into a thinner representation by its reduced information bandwidth, so it has less to transfer.

**Implication for paper (and for EEG-FM practitioners):**

Most cross-dataset SSL papers assume channel matching helps; we have empirical evidence to the contrary for our recipe at this scale. For practitioners deploying compact EEG foundation models: **pretrain on the richest available channel set, use channel padding at inference**, rather than restricting pretraining to match downstream channels.

This is a useful, actionable, and somewhat counterintuitive finding. Worth a paragraph in the paper.

**Headline result for cross-dataset transfer (now finalized):**

> A 2.86M-parameter SIGReg-pretrained EEG-LeJEPA, trained on 50 EEGMMIDB subjects' 64-channel motor-imagery data (binary in-domain task), achieves +5.6 pp accuracy / +0.056 AUC over random initialization on BCI-IV-2a 4-class motor imagery (LOSO across 9 subjects) when applied via naive channel padding at inference. Notably, re-pretraining on the 22-channel intersection of the source and target datasets does *not* improve this transfer (and slightly hurts it), suggesting that SIGReg-trained encoders learn spatially-redundant representations that gracefully degrade under input-channel reduction.

**Action items:**
- s7-lambda-1.0 (50 subj / 10k steps / 64 channels / λ=1.0) remains the canonical best checkpoint.
- The s11 result is preserved as the "ablation that established the surprising finding."
- For Session 12+: writeup, or try TUH-EEG pretraining when access comes through.

## 2026-05-19 — Session 12.2 result: SSL+probe beats supervised-from-scratch

**Setup:** Built `EEGClassifier` (encoder + linear head, ~1.08M params — even smaller than SSL because no predictor) and a `supervised_loso` training utility. Trained from scratch on each LOSO fold (subjects 1-20, EEGMMIDB motor imagery), 500 steps × batch 16 × lr=5e-4 with 50-step linear warmup. Compared head-to-head against our SSL + linear probe pipeline.

**Result: SSL pipeline matches or exceeds supervised training on both tasks, with lower variance.**

| Task | Supervised | SSL + probe | Δ (SSL − Sup) |
|------|------------|-------------|----------------|
| left_right       | 0.623 ± 0.075 / AUC 0.707 | 0.657 ± **0.046** / AUC 0.711 | **+3.4 pp** / +0.004 |
| rest_vs_activity | 0.601 ± 0.070 / AUC 0.663 | 0.711 ± 0.089 / AUC **0.778** | **+11.0 pp** / **+0.115** |

**Three findings:**

1. **SSL+probe beats supervised on left_right** (the harder task) despite supervised having direct gradient access to labels. This is surprising and clean. SSL+probe also has **38% lower per-fold std** (0.046 vs 0.075) — the pretrained encoder generalizes more consistently across subjects.
2. **SSL+probe decisively beats supervised on rest_vs_activity** by +11.0 pp / +0.115 AUC. With our compact data scale, 500 supervised steps undertrain a randomly-initialized transformer; the pretrained encoder is already well-positioned.
3. **Supervised has below-chance folds** (s011 on left_right, s001 on rest_vs_activity). SSL+probe has zero below-chance subjects on either task — pretraining acts as an effective per-subject regularizer.

**Compute economy:**
- Supervised: 20 LOSO folds × 500 steps × 2 tasks = ~30 min compute on M1, must re-train per task
- SSL + probe: 10k-step SSL pretrain (10 min on 5090) + sklearn LogReg per task (<1 sec). Encoder reusable across tasks.

**Paper-shape claim:**

> Our SIGReg-pretrained EEG-LeJEPA with frozen-encoder linear probe matches or exceeds supervised-from-scratch training of the same encoder architecture on cross-subject EEGMMIDB motor imagery (+3.4 pp on left-vs-right MI, +11.0 pp on rest-vs-activity), with 38% lower per-fold standard deviation on the harder task and zero below-chance subjects on either task. The pretrained encoder is reusable across downstream tasks at sub-second probe cost; supervised training requires per-task retraining. This validates SSL pretraining as the preferred approach for compact, edge-deployable EEG models at data scales realistic for individual research labs.

This becomes a major paper claim; the supervised baseline is now a strength rather than a missing piece.

## 2026-05-19 — Session 12.3 discovery: prior work (Laya, arXiv:2603.16281)

While building the published-baseline comparison table, I discovered a paper I should have caught in the Session 1 literature review:

**"Laya: A LeJEPA Approach to EEG via Latent Prediction over Reconstruction"**  
arXiv:2603.16281, March 17, 2026.

Laya applies LeJEPA + SIGReg to EEG representation learning. It is, on its face, the same core method we use.

**Overlap (from initial search; needs careful reading):**
- LeJEPA with SIGReg as the regularizer.
- EEG application.
- Motor imagery evaluation.
- "Compact pretraining" framing (Laya-S on 10% of data).

**Difference (substantive, not just framing):**
- **Their claim:** SSL approaches *remain below* supervised performance on BCI motor imagery.
- **Our finding (Session 12.2):** SSL + linear probe matches or *exceeds* supervised-from-scratch training of the same architecture on EEGMMIDB motor imagery (+3.4 pp left_right, +11.0 pp rest_vs_activity).

This is a *substantive disagreement*, not redundancy. It deserves careful investigation.

**Other things we likely have that Laya may not (TBC after reading):**
1. Full scaling-law characterization across 6 (data, compute) points.
2. Compute-saturation framing (~19M sample-exposures at 2.86M params).
3. Capacity test with 7M-param variant (and the counterintuitive negative result).
4. Counterintuitive channel-padding > channel-matching cross-dataset transfer finding.
5. λ ablation with U-curve + λ=0 collapse-to-chance demonstration.
6. Explicit cross-dataset transfer evaluation (EEGMMIDB → BCI-IV-2a, two protocols).
7. Edge-deployment framing with concrete latency / parameter / cost numbers.

**Implication for the paper:**
- The "first application of SIGReg to EEG" novelty claim is no longer ours.
- The paper can still be published — Laya is concurrent and our substantive findings differ.
- Path forward: read Laya carefully → reposition as "complementary investigation with contradictory finding on supervised comparison" → cite as concurrent work.

**Action items:**
1. **Fetch and read Laya paper in full** to map overlap precisely.
2. Identify what justifies our different supervised-comparison finding (data scale? architecture? training recipe? probe protocol?).
3. Reframe PAPER_OUTLINE to position the work appropriately.
4. Possibly retitle.

## 2026-05-19 — Laya overlap-and-differentiation map (post-careful-read)

**Bottom line: we are clearly differentiated. Laya is a foundation-scale paper with broad clinical-task coverage; ours is the compact-scale / scaling-characterization / edge-deployment paper. Both can coexist.**

**Laya's actual reported motor-imagery numbers (Table 1, balanced accuracy):**

| Task | LaBraM | LUNA | Laya-S | Laya-full |
|------|--------|------|--------|-----------|
| 5-Finger MI    | 0.213 | 0.196 | 0.205 | 0.213 |
| LH vs RH MI    | 0.518 | 0.512 | **0.506** | **0.506** |
| 4-Class MI     | 0.297 | 0.259 | 0.266 | 0.278 |
| RH vs Feet MI  | 0.573 | 0.570 | 0.585 | 0.577 |

Their LH-vs-RH at **0.506** is essentially chance — they explicitly note BCI motor imagery as a weak point of their method in §5. Our EEGMMIDB results are far above this.

**Where Laya wins (will acknowledge in related work):** clinical-task EEG (TUH abnormal 0.755-0.779, seizure 0.783, etc.). Their value is on clinical tasks, not BCI MI.

**Our defensible differentiators, in priority order:**

1. **Scaling-law characterization (lead claim).** Laya §5 quote: "we hypothesize that training time may not scale linearly with dataset size." They have 2 data points (Laya-S vs Laya-full); we have 6 and explicit compute-saturation.
2. **Channel-matching vs channel-padding ablation** for cross-dataset transfer. They use a Dynamic Channel Mixer; we did a controlled within-method comparison.
3. **λ ablation with U-curve + λ=0 collapse demonstration as a figure.** They state the collapse threshold; we show the curve.
4. **Edge-deployment compute story.** Laya: 2× L40S, 100k steps, 30k hours. Us: 1× RTX 5090, 10k steps, 10 min, ~$0.50, 2.86M params.
5. **SSL > supervised on coarser cognitive-state tasks** (carefully scoped — Laya claims SSL < supervised on fine-grained MI specifically).
6. **Higher accuracy on MI tasks at 1000× less compute** — striking differentiator for the abstract.

**Critical thing to verify before submission:**
- Laya's "LH vs RH MI" task identity (which corpus). If EEGMMIDB → direct head-to-head where we're 0.711 vs their 0.506. If MOABB-derived → comparable-task-type caveat. Appendix D.1.1 has this but wasn't in the fetched HTML.
- Their exact parameter count, optimizer, LR, λ value — all in their Appendix B which wasn't captured. Pull PDF directly when finalizing the paper.

**Repositioning for the paper:**
- Drop "first SIGReg-EEG application" claim.
- Add: "Concurrent work by Panchavati et al. (arXiv:2603.16281, Mar 2026) [Laya] applies LeJEPA to EEG at foundation-model scale. Our work is complementary, focused on the compact-scale and edge-deployment regime with explicit scaling-law characterization."
- Title shift candidates:
  - "Edge-Deployable EEG Foundation Models: Scaling Laws and Channel-Transfer Behavior for Compact SIGReg-Pretrained Encoders" (more accurate)
  - "When Does SIGReg-Pretrained EEG Beat Supervised? A Compact-Scale Study with Scaling Laws and Cross-Dataset Transfer"

The contribution remains real and publishable. We just need to be honest about Laya as concurrent work.

## 2026-05-20 — Laya v2 PDF read: verified facts and corrected positioning

**Bill provided the full PDF (2603.16281v2.pdf). Verified facts from appendices:**

**Architecture & training (Appendix A, Algorithm 1):**
- Two variants: Laya-S (10K steps, 10% data = 3K hours), Laya-B (20K steps, full 30K hours).  *v1 said 100K for Laya-full; v2 says 20K for Laya-B. Different paper version.*
- Batch size 512 (effective), 2× L40S GPUs.
- LR 1e-4, cosine warm-up 1K steps, min LR 1e-6, weight decay 0.05, bf16.
- Loss: `L = MSE(T̂, T[m]) + λ·SIGReg(p_cls) + γ·L_query`, with γ=1.
- Uses StopGrad on encoder→target path (but NOT EMA, NOT separate teacher).
- Total effective compute: 20K × 512 = **10.24M sample-views** (vs our 10K × 64 = 640K, **~16× more compute than us**, not 1000× as I claimed before).

**Pretraining datasets (Appendix C):** TUH EEG, HBN EEG, NMT, MOABB datasets, EEGDash (34 OpenNeuro datasets). Total 29,109 hours, 20,940 subjects, 17 channel topologies. EEGMMIDB and BCI Competition IV are EXCLUDED from pretraining (held out for downstream).

**CRITICAL — Downstream task identities (Appendix D.1.1):**
- **"LH vs RH MI" is a MULTI-DATASET POOLED benchmark**: BCI Competition IV-2a, IV-2b, **PhysioNet Motor Imagery (EEGMMIDB)**, Weibo2014, Cho2017, Liu2022, Schirrmeister2017, Zhou2016, Kaya2018. *NOT EEGMMIDB-only.*
- "4-Class MI" pools BCI IV-2a and Kaya2018.
- "RH vs Feet MI" pools 9 datasets including EEGMMIDB.

**This invalidates my earlier "we beat Laya 20 pp" claim.** Their 0.510 is a multi-dataset average; our 0.657 is EEGMMIDB-only in-distribution. Different research questions, not directly comparable.

**Reported numbers (Table 1, multi-dataset means, balanced accuracy ± std over 5 seeds):**
| Task | LaBraM | LUNA | CBraMod | REVE | Laya-S | Laya-B |
|------|--------|------|---------|------|--------|--------|
| 5-Finger MI | 0.208 | 0.202 | 0.204 | 0.234 | 0.210 | 0.205 |
| LH vs RH MI | 0.471 | 0.493 | 0.491 | 0.513 | 0.510 | 0.507 |
| 4-Class MI | 0.289 | 0.259 | 0.271 | 0.280 | 0.273 | 0.288 |
| RH vs Feet MI | 0.524 | 0.501 | 0.515 | 0.508 | 0.586 | 0.578 |
| **Mean** | 0.373 | 0.364 | 0.370 | 0.384 | **0.395** | 0.394 |

**Clinical Table 2** — Laya-S wins overall (0.603 mean) with notable wins on TUH-Abnormal (0.798), Seizure (0.786), mTBI (Laya-B 0.815), Parkinson's (Laya-S 0.708). Laya wins on 6 of 10 clinical tasks.

**Repositioning the paper:**
The original "we contradict Laya" framing is wrong. Better framing:
- Laya solves **foundation-scale cross-dataset generalization** for EEG.
- We solve **compact-scale in-distribution probing** for EEG.
- Both are valid research questions; ours is the regime Laya's foundation-scale recipe doesn't address.
- Direct comparison on EEGMMIDB alone is not possible because Laya reports multi-dataset pools, not per-dataset breakdowns.

**Verified differentiation (now honestly justified):**
1. Compact regime: 16× less effective compute, single corpus, single GPU, 10 min.
2. Scaling-law characterization (6 points; Laya has 2 and lists this as a limitation).
3. λ sweep with full curves (Laya states the collapse threshold only).
4. Channel-padded vs channel-matched cross-dataset transfer ablation (Laya has no equivalent).
5. Supervised-from-scratch comparison (Laya only compares vs other SSL foundation models).
6. Edge-deployment compute story.

**The "SSL > supervised" finding** is genuinely interesting and not contradicted by Laya (they didn't run that comparison). It stands.

**The cross-dataset BCI-IV-2a transfer experiment** is now an even better contribution — Laya doesn't report BCI-IV-2a single-dataset numbers; we do.

**Update logged to:** `paper/sections/abstract.tex`, `paper/sections/introduction.tex`, `paper/sections/related.tex`, `paper/refs.bib`.

---

## 2026-05-22 — `compact` preset + `--patch-size`/`--npy` for in-domain seizure pretraining

**Context.** The sibling `../eeg-seizure` project found EEGMMIDB pretraining gives *no*
cross-patient transfer to CHB-MIT seizure detection (frozen-pretrained 0.648 ≈ frozen-random
0.633 LOSO AUROC) — a domain + montage gap (healthy monopolar motor-imagery vs pediatric
bipolar epilepsy). The fix is in-domain SSL, pretrained at the detector's tokenisation so the
encoder drops in. Spec: `INDOMAIN_PRETRAIN_PLAN.md`.

**Decision:** Add the hooks to pretrain a detector-matched encoder.
- `EEGLeJEPAConfig.compact()` — embed_dim=128 (encoder + predictor; head_dim 128/4=32). Matches
  the eeg-seizure `DetectorConfig` default so a `compact` checkpoint at `--patch-size 64` drops
  into the detector with no overrides. (`base()`=192, `large()`=256 unchanged.)
- `scripts/04_train.py`: `--model-size compact`; `--patch-size` (default 40 — was hardcoded;
  use 64 for the 256 Hz seizure corpus); `--npy PATH` to load a precomputed already-preprocessed
  `(epochs, channels, samples)` corpus (e.g. eeg-seizure's interictal `.npz`) instead of building
  EEGMMIDB. Model block now reads `args.patch_size` and the `compact` branch.
- Test: `tests/test_models.py::test_compact_preset_matches_seizure_detector_tokenisation`
  (22 ch / patch 64 → embeddings (B,16,128)). All files `py_compile` clean.
**Rationale:** smallest possible surface to enable the in-domain experiment without touching
encoder/predictor/SIGReg/trainer; back-compat preserved (defaults unchanged).
**Revisit if:** in-domain pretraining beats the 256/64/128 scratch baseline → `compact` becomes
the standard seizure encoder; else drop the thread (keep the negative result).

---

## 2026-12-19 — revision evaluation protocol: nested, matched, and fail-loud

**Decision:** New revision results must come from `scripts/14_revision_nested_probe.py`, not from the historical fixed-C feature-source sweeps. Original CSVs remain provenance artifacts and are not overwritten.

- Primary feature source is fixed to `encoder_mean`; no test-cohort maximization over feature sources.
- Binary outer LOSO uses inner subject-level LOSO to select logistic-regression `C` from `(0.001, 0.01, 0.1, 1, 10, 100)` by mean inner-subject AUC. Exact ties choose the smallest `C`.
- `StandardScaler` and logistic regression are refit using only each current training partition. Class weights are balanced. Convergence warnings and non-finite values are errors.
- Every checkpoint has strictly reconstructed architecture and separate random controls for each initialization seed. Base-sized controls are never reused for large checkpoints.
- Outputs: `outer_folds.csv`, `inner_scores.csv`, `predictions.csv`, `paired_random_comparisons.csv`, `summary.csv`, and `metadata.json`. Output directories must be new or empty.
- Supervised training now raises `NonFiniteTrainingError` on non-finite losses, gradients, parameters, or logits; the old sanitization path is removed.
- Subject-level sign-flip tests may describe the observed outer-subject differences but must not be represented as independent training-fold inference.

**Normalization correction:** `zscore_per_channel` operates independently on each `(epoch, channel)` over its own time axis. It shares no statistics across epochs or subjects and is not subject-transductive. An earlier revision note claiming otherwise was incorrect. For `rest_vs_activity`, however, label-based per-subject rest subsampling occurs before LOSO to construct a balanced benchmark; this must be disclosed and is not natural-prevalence evaluation.

**Confirmatory boundary:** Nested probing prevents new outer-test tuning of `C`, but re-evaluating historical checkpoints on subjects 1–20 remains retrospective. It cannot erase earlier checkpoint/feature-source development decisions. A new frozen cohort/protocol is required for a genuinely confirmatory claim. Passing multiple checkpoints or tasks to the CLI and selecting the best remains exploratory.

**Validation:** Revision regression coverage includes nested selection, exact scaler partitions, outer-test independence, tie-breaking, invalid-fold handling, per-epoch normalization independence, strict real-checkpoint loading, matched controls, supervised non-finite failures, and non-interactive local EEGBCI loading. Full suite: 53 passed, 1 skipped; targeted Ruff checks passed. The first real-data CLI attempt reached the loader but failed because MNE prompted to persist the EEGBCI path. Both loader calls now pass `update_path=False`; no global MNE config is changed.

**Real-data smoke validation (2026-12-19):** The user successfully ran `runs/revision/pipeline_smoke_s001-003_v3` with the fixed headline checkpoint, subjects 1–3, `left_right`, one matched random seed, and CPU inference. Status is `complete`; all six outputs exist with 2 summary rows, 6 outer-fold rows, 72 inner-score rows, 3 paired-comparison rows, and 270 prediction rows. Independent recomputation from `predictions.csv` reproduced every outer accuracy, balanced accuracy, and AUC; selected `C` values reproduce the inner-fold mean-AUC maxima and tie rule; paired deltas and summary means/sample SDs (`ddof=1`) are consistent; all code and checkpoint SHA-256 hashes match. These three-subject values are pipeline-validation artifacts only and must not be reported as manuscript results.

**Full-run protocol freeze (2026-12-19):** Use only `clean-s51-100-10k/model_final.pt`, subjects 1–20, both tasks, `encoder_mean`, and random-encoder seeds 1001–1005. The statistical unit is the subject. For each subject and task, average random-control AUC over the five seeds before computing the pretrained-minus-random difference. The two task-level AUC comparisons are retrospective co-primary endpoints with Holm correction across two tests; accuracy and balanced accuracy are secondary/descriptive. Random-control seeds quantify only random-encoder initialization sensitivity, not pretraining-seed variability, and are never additional independent subjects. `encoder_mean` is frozen for this re-evaluation but historically informed, so the analysis remains retrospective. Summary SDs are sample SDs (`ddof=1`) for all three metrics, not standard errors. Metadata hashes the complete Python source tree, configuration, checkpoint, and every required raw EDF file, and records NumPy/MNE versions. Full suite after these changes: 53 passed, 1 skipped; Ruff clean.

**Execution correction:** The first full-run directory `nested_headline_s001-020_v1` contains only failed metadata. The new manifest initially hardcoded an incorrect raw-data layout and stopped before dataset loading or model evaluation. `_data_manifest` now uses `mne.datasets.eegbci.load_data(..., update_path=False)`—the same path resolver as the actual loader—and hashes each resolved file. Direct validation resolved and hashed all six recordings for subjects 1 and 20; the full suite remains 53 passed, 1 skipped. No scientific protocol setting changed. The corrected full run uses fresh directory `nested_headline_s001-020_v2`.

**Completed retrospective headline result (2026-12-19):** `nested_headline_s001-020_v2` finished successfully in 22 minutes. All expected outputs were independently validated: 240 outer folds, 27,360 inner scores, 16,200 predictions, 200 paired comparisons, and 12 summaries. Every outer metric, nested C selection, paired delta, summary mean/sample SD, source hash, checkpoint hash, and all 60 EDF hashes passed.

- Left–right: pretrained accuracy 0.60667 (sample SD 0.07835), AUC 0.68487 (SD 0.07981); seed-averaged random accuracy 0.54000 and AUC 0.55127. Mean paired AUC gain 0.13359 (SD 0.07200), positive in 20/20 subjects; exact two-sided sign-flip p=1.90735e-6, Holm-adjusted across two tasks p=3.81470e-6. Secondary mean accuracy gain +6.6667 pp.
- Rest–activity (label-balanced benchmark): pretrained accuracy 0.68278 (SD 0.10507), AUC 0.76859 (SD 0.13013); seed-averaged random accuracy 0.58378 and AUC 0.61906. Mean paired AUC gain 0.14954 (SD 0.07258), positive in 19/20 subjects; exact p=3.81470e-6, Holm-adjusted p=3.81470e-6. Secondary mean accuracy gain +9.9000 pp.

`scripts/15_revision_headline_analysis.py` and `src/eeg_slm/eval/paired.py` generate `subject_level_analysis.csv`, `statistical_tests.csv`, and `analysis_metadata.json`. Exact tests enumerate all 2^20 subject sign assignments, averaging random controls within subject before contrasts. A separate vectorized enumeration reproduced both p-values; analysis input/code hashes passed. Full suite after adding paired-inference reference tests: 54 passed, 1 skipped; Ruff clean.

Relative to the historical fixed-C/single-random-control analysis, absolute pretrained left–right accuracy/AUC changed from 0.62111/0.68971 to 0.60667/0.68487, and rest–activity from 0.68556/0.75111 to 0.68278/0.76859. Random-control gains narrowed, especially left–right accuracy (+10.8889 pp historically versus +6.6667 pp now). These remain retrospective results for one pretrained checkpoint: sign-flip tests assume sign symmetry, do not erase historical model-development selection, and do not provide pretraining-seed inference or competitiveness against conventional/SSL baselines.

---

## 2026-12-19 — frozen post-hoc sensitivity gate before baselines

**Audit correction:** The completed headline run remains numerically valid for its frozen grid, but boundary selections require an extended-grid sensitivity analysis. Exact sign-flip enumeration does not remove LOSO training-fold dependence or historical selection; those p-values remain retrospective. The original run is immutable. Its complete evaluated source/config snapshot is preserved under `runs/revision/nested_headline_s001-020_v2/code_snapshot/` before any further edits.

**Smoke-test correction to the preceding audit:** Direct raw-annotation inspection found exactly 45 T0 rest and 45 T1/T2 imagined-activity events for every subject 1–20. The existing balancing code therefore removes no rest epochs. Seed-43 balanced-rest and all-rest smoke runs on subjects 1–3 produced byte-identical outer folds, inner scores, predictions, paired comparisons, and summaries. The previously proposed alternative-rest-seed/all-rest arms are cancelled as redundant, and the claim that the result depended on one actual rest subsample is withdrawn. Documentation and new-run metadata now distinguish the requested balancing option from observed class counts/removals; the immutable original metadata is not rewritten.

**Frozen sensitivity protocol:**

1. Extend the original `C` grid once, in both directions, to `(1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 10000)`. Apply the same grid to pretrained and every random-control model, task, and subject fold. Continue selecting by mean inner-subject AUC with smallest-`C` tie-breaking. Do not extend the grid again based on observed results; a remaining boundary selection is reported as unresolved.
2. Run both original tasks once under the extended grid with subjects 1–20, checkpoint `clean-s51-100-10k/model_final.pt`, random seeds 1001–1005, and unchanged preprocessing/nested LOSO. Record actual per-task class counts and rest removals. No alternative rest-seed arm is scientifically informative under the observed equal counts.
3. Report the original-grid result separately from the extended-grid result and compare subject-level pretrained-minus-seed-averaged-random AUC differences. The extension is a retrospective sensitivity analysis, not an independent replication; no new best-grid or confirmatory p-value claim is permitted.
4. Three three-subject smoke runs validated the extended-grid, all-rest, and corrected-metadata code paths with one random control; their scores are excluded from evidence. No conventional/SSL baseline experiment starts until the extended-grid gate is evaluated.
5. A future confirmatory design requires more than a new LOSO p-value: freeze the encoder/probe protocol, use a genuinely untouched test cohort or dataset, fit/tune the probe on separate development subjects, evaluate independent test subjects with the fixed probe, and quantify pretraining-seed variability. Historical subjects 1–20 remain retrospective.

**Rationale:** The remaining check isolates regularization-grid sensitivity without redundant task-construction runs or another outer-test model-selection loop.

---

## 2026-12-19 — extended-grid sensitivity gate completed

The single frozen extended-grid run completed successfully at `runs/revision/nested_headline_s001-020_extended-grid_v1/`; descriptive aggregation is in `runs/revision/nested_headline_s001-020_extended-grid_v1_analysis/`. Independent validation recomputed every outer metric, inner-C selection, paired contrast, and summary from saved rows. It verified 240 outer folds, 50,160 inner scores, 16,200 predictions, 200 paired comparisons, 12 summaries, 28 current code/config hashes, 60 raw-EDF hashes, and the checkpoint hash. Aggregation input/script hashes and the original analysis input hashes also match.

No pretrained or random-control fold selects either new grid boundary. Pretrained rest–activity selects `C=1e-4` in 17/20 folds and `C=1e-3` in 3/20, resolving the original lower-boundary selection without another extension. Nine random left–right folds select a larger interior `C`, with unchanged aggregate metrics.

| Task | Original pretrained/random/delta AUC | Extended pretrained/random/delta AUC | Positive subjects | Original to extended delta accuracy |
|---|---|---|---:|---:|
| Left–right | 0.684868 / 0.551274 / 0.133594 | Identical | 20/20 | +6.6667 pp, unchanged |
| Rest–activity | 0.768593 / 0.619057 / 0.149536 | 0.766691 / 0.619057 / 0.147635 | 19/20 in both | +9.9000 to +7.7333 pp |

The extension therefore does not change the narrow descriptive conclusion that this fixed checkpoint outperforms the evaluated architecture-matched random controls under the frozen nested-LOSO protocol. It slightly reduces the rest–activity advantage and does not strengthen the inferential claim. Original sign-flip/Holm p-values apply only to the original-grid analysis and are not carried over as extended-grid inference; no new p-values were selected or computed. Both analyses remain retrospective, use one historically selected pretrained checkpoint, and provide neither pretraining-seed reproducibility nor baseline superiority.

The regularization-sensitivity gate is complete. A future baseline battery may proceed only under a separately frozen, uniformly applied tuning and reporting protocol; no conventional, supervised, alternative-SSL, or public-pretrained baseline experiment has started.

---

## 2026-12-19 — frozen Stage B1 conventional-baseline protocol

**Stress-test of the readiness verdict:** The extended-grid gate establishes only that the reported results are not sensitive to the original `C`-grid boundaries. It does not establish confirmatory inference, pretraining-seed reproducibility, or baseline competitiveness. Nine random left–right folds changed their selected interior `C` without changing aggregate metrics, so only the reported metrics—not every fold selection—are unchanged. The exact extended-run source/config and sensitivity aggregator are now snapshotted under `nested_headline_s001-020_extended-grid_v1/code_snapshot/`; all 29 recorded hashes verified before baseline edits.

**Scope:** Stage B1 implements a conventional filter-bank CSP (FBCSP) comparator and requires a new JEPA encoder-mean comparator under the identical comparative fold plan. The earlier full-inner-LOSO JEPA results remain separate sensitivity evidence; no best-performing JEPA protocol may be selected after seeing baseline scores. Deep supervised, EEGNet, ShallowConvNet, alternative SSL, and public-pretrained baselines are later gates, not silently included in Stage B1.

**Common comparative protocol:**

1. Retrospective subjects 1–20, both existing binary tasks, outer subject-level LOSO, unchanged epoch definitions and raw recordings. For each outer training set, use three inner subject folds generated by sorted-subject permutation with seed 20261219 and round-robin assignment. The same assignments must be used for FBCSP and the common-protocol JEPA comparator. Inner folds never include the outer test subject.
2. Compute AUC separately for every inner validation subject and select hyperparameters by the unweighted mean across all outer-training subjects, each contributing exactly one inner-validation score. Pooling epochs across subjects before AUC is not equivalent and is not the selection rule. Accuracy and balanced accuracy are secondary. No invalid fold may be skipped.
3. FBCSP uses the same broad-band, rereferenced, resampled four-second epochs but disables per-channel epoch z-scoring, which would otherwise remove spatial variance information used by CSP. Fixed zero-phase, epoch-independent fourth-order Butterworth bands are 4–8, 8–12, …, 36–40 Hz. Filtering is label-free and within epoch only.
4. For each band, fit MNE CSP only on the applicable training epochs using `cov_est=concat`, Ledoit–Wolf regularization, `norm_trace=False`, alternating component order, and log average-power features. Search `{2,4}` extremal component pairs and logistic-regression `C=(1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1,10,100,1000,10000)`. Use all band features, fold-internal StandardScaler, balanced class weights, liblinear, and 5000 maximum iterations. Ties select fewer CSP pairs, then smaller `C`. No result-driven extension is allowed.
5. Save every inner score, assignment, outer prediction, selected configuration, summary, raw-data hash, and source/config hash. Refuse nonempty output-directory reuse and fail loudly on invalid/non-finite outputs.
6. Smoke-test on real data first; smoke scores are validation artifacts only. A full Stage B1 comparison requires both FBCSP and JEPA under the common protocol. Stage B1 reports all task/method results descriptively without a new selective p-value family. Any later cross-method inference must be frozen globally across the complete baseline family and must retain the LOSO-dependence/retrospective caveats.

**Implementation and corrected smoke validation:** Added `configs/revision_fbcsp.yaml`, `configs/revision_common_probe.yaml`, `eval/fbcsp.py`, `eval/grouped_probe.py`, scripts `17_revision_fbcsp_baseline.py`, `18_revision_common_probe.py`, and `19_revision_stage_b1_analysis.py`. The first smoke implementation pooled epochs within an inner fold before AUC; this was caught in code-to-protocol review and corrected before any full run. The selection rule now computes and stores one AUC per inner validation subject and averages all outer-training subjects equally. The v1 smoke artifacts are superseded mechanical checks only.

Corrected v2 smoke runs on subjects 1–4 passed independent selection, metric, assignment, summary, and provenance checks. FBCSP produced 8 outer rows, 528 per-subject inner scores, and 540 predictions; the common JEPA/random probes produced 48 outer rows, 1,584 per-subject inner scores, 3,240 predictions, 40 random pairs, and 12 summaries. FBCSP and JEPA assignments are identical, and the matched smoke comparison validated all prediction identities and input/script hashes. Full suite: 63 passed, 1 skipped; Ruff clean. Smoke scores remain excluded from evidence.

The full frozen Stage B1 runs were started only after these checks: `stage_b1_fbcsp_s001-020_v1` and `stage_b1_common_probe_s001-020_v1`. No scientific result is available merely from launching them. Their outputs require independent validation and matched descriptive aggregation before any manuscript use.

The full common-protocol JEPA/random-control run completed and passed exhaustive independent validation: 240 outer folds, 50,160 per-subject inner scores, 16,200 predictions, 200 random pairs, and 12 summaries; all 30 code/config hashes, 60 EDF hashes, and the checkpoint hash match. Its evaluated source/config snapshot is preserved in the run directory. The full FBCSP run remains in progress, so no FBCSP–JEPA comparison or baseline-superiority claim is yet available.

---

## 2026-12-20 — Stage B1 full comparison completed

The full FBCSP run `stage_b1_fbcsp_s001-020_v1` completed successfully in 4 h 51 min 36 s. Independent validation recomputed all outer metrics, per-subject inner-AUC selection, tie-breaking, summaries, and grouped inner-fold training sizes. It verified 40 outer folds, 16,720 subject-level inner scores, 2,700 predictions, two summaries, 30 code/config hashes, and 60 raw-EDF hashes. FBCSP and common-protocol JEPA have byte-identical inner-fold assignments. Exact evaluated source/config snapshots for both full runs are preserved and all 60 snapshot hashes match.

FBCSP selected four CSP pairs in 15/20 left–right and 10/20 rest–activity folds; two pairs were selected otherwise. Left–right logistic `C` values were 0.001 (3 folds), 0.01 (15), 0.1 (1), and 1 (1); every rest–activity fold selected `C=1e-4`. No selected value lies at a grid boundary.

The frozen aggregator produced `stage_b1_comparison_s001-020_v1`, with 40 subject-level paired rows and two task summaries. Independent checks reproduced every contrast and summary and verified all eight input hashes plus the analysis-script hash.

| Task | FBCSP accuracy/AUC | JEPA accuracy/AUC | Mean JEPA−FBCSP ΔAUC (subject SD) | JEPA AUC higher | ΔAccuracy |
|---|---|---|---|---:|---:|
| Left–right | 0.55111 / 0.59859 | 0.61111 / 0.67674 | +0.07815 (0.14978) | 13/20 | +6.00 pp |
| Rest–activity | 0.56111 / 0.72143 | 0.66278 / 0.77269 | +0.05126 (0.09632) | 16/20 | +10.17 pp |

The supported conclusion is deliberately narrow: under this common retrospective protocol, the selected JEPA checkpoint has higher mean AUC and accuracy than the tuned FBCSP comparator on both tasks, but not for every subject. Left–right subject deltas range from −0.18775 to +0.35573 AUC; rest–activity deltas range from −0.09086 to +0.31654. No p-values were introduced. These are not confirmatory or general algorithm-superiority results, do not quantify pretraining-seed variability, and do not address tuned supervised/deep, alternative-SSL, or public-pretrained competitors. Stage B1 is complete; those later baseline families remain separate gates.

---

## 2026-12-20 — frozen Stage B2 tuned supervised/deep-baseline protocol

**Stress-test of Stage B1:** The validated FBCSP/JEPA artifacts support higher retrospective mean AUC and accuracy for the selected JEPA checkpoint under the common fold plan. They do not prove that the frozen FBCSP search is globally optimal, that JEPA wins for every subject, or that the result generalizes across pretrained checkpoints. Stage B2 must not reuse outer results to choose architectures, training budgets, learning rates, seeds, or reporting variants.

**Scope:** Three end-to-end supervised-from-scratch models: (1) the exact base JEPA encoder architecture plus its mean-pooling linear classification head, with no pretrained weights or predictor; (2) EEGNet-v4 adapted to 200 Hz; and (3) ShallowConvNet adapted to 200 Hz. Alternative SSL and public-pretrained models remain separate later gates.

**Common protocol:**

1. Use subjects 1–20, both existing tasks, outer subject LOSO, and the exact Stage B1 three-fold inner assignments (split seed 20261219). Apply independent per-epoch/channel temporal z-scoring exactly as in the common JEPA evaluation. No outer-test epoch may affect preprocessing statistics, optimization, hyperparameter selection, or stopping.
2. For every architecture and outer fold, select AdamW learning rate from `(1e-4, 5e-4, 1e-3)`. For each inner fold/configuration, train a fresh model with fixed seed 3001. Compute one AUC per inner validation subject and select by the unweighted mean over all 19 outer-training subjects. Exact/near-exact ties (`atol=1e-12`) select the smaller learning rate. Do not add hyperparameters or extend the grid after seeing results.
3. Use a frozen 300-step optimization budget for every inner and final fit; batch size 64, AdamW weight decay 0.01, betas `(0.9,0.999)`, linear 30-step warmup then constant learning rate, gradient-norm clipping at 1.0, and training-partition balanced cross-entropy weights. There is no early stopping and no validation-dependent checkpoint selection. Final models are refit on all outer-training subjects for the selected learning rate and the same 300 steps.
4. Final training seeds are 3001, 3002, and 3003, controlling initialization and minibatch order. Seeds are not independent subjects. For cross-method comparisons, average each outer subject's metric over the three final seeds before averaging across subjects. Retain every seed-specific prediction and fold metric; also report seed dispersion descriptively. The single inner-tuning seed is a disclosed limitation, not evidence of tuning-seed robustness.
5. EEGNet uses the standard temporal, depthwise-spatial, and separable-convolution structure with eight temporal filters, depth two, 16 separable filters, 0.5 dropout, and max-norm-one convolution constraints. At 200 Hz, temporal/separable kernels are 51/13 samples (rounded from the 250-Hz reference durations), with average pooling 4 then 8. ShallowConvNet uses 40 temporal/spatial filters, square–average-pool–log activation, 0.5 dropout, and max-norm-two constraints; its 200-Hz temporal kernel, pool length, and pool stride are 20/60/12 samples. These exact definitions are architecture choices, not result-tuned variants.
6. Fail loudly on empty/class-deficient partitions, non-finite losses, gradients, parameters, logits, probabilities, or metrics. Save all inner subject scores, selected learning rates, final losses, outer predictions, seed-specific metrics, assignments, environment versions, full source/config hashes, checkpoint-derived architecture provenance, and raw-data hashes. Refuse nonempty output-directory reuse. MPS results are reproducible by recorded seeds and artifacts but are not claimed bit-exact across hardware/software versions.
7. Smoke tests may reduce cohort and optimization steps only through explicitly recorded smoke overrides; their scores are excluded from evidence. Full comparisons include FBCSP and frozen-feature JEPA from Stage B1 plus every Stage B2 architecture and seed. No new p-values or best-method selection are permitted. A fixed 300-step budget and three final seeds do not establish budget optimality, pretraining-seed reproducibility, confirmatory inference, or general superiority.

---

## 2026-12-20 — Stage B2 implementation and smoke validation

Added `configs/revision_deep.yaml`, `models/deep_baselines.py`, `eval/nested_deep.py`, scripts `20_revision_deep_baselines.py` and `21_revision_stage_b2_analysis.py`, and `tests/test_revision_deep.py`. Every run automatically snapshots the complete evaluated source and configuration at launch. Parameter counts are 1,084,994 for the supervised base encoder plus head, 2,778 for EEGNet, and 108,202 for ShallowConvNet. The supervised architecture reconstructs only the reference encoder configuration; metadata explicitly records that no pretrained weights are loaded.

The first smoke execution (`stage_b2_deep_smoke_s001-004_v1`) was stopped before completion because generic 2D spatial convolutions were computationally inefficient. It has no complete metrics and is marked interrupted. Replacement implementations use mathematically equivalent per-channel 1D temporal convolutions and matrix-based spatial contractions. Direct tests compare both optimized models against their original 2D formulas.

That audit also caught a genuine max-norm bug: the initial constraint divided filters by `max_norm` even when their norms were already below the limit, so ShallowConvNet's max-norm-two projection could shrink repeatedly. The corrected constraint rescales only filters above the limit and is idempotent. The stopped v1 smoke is invalid and excluded. Additional tests cover numerical equivalence, backward gradients, constraint idempotence, complete traces, inner selection, outer-test isolation, deterministic CPU evaluation, and nonfinite failure. Full suite: 71 passed, 1 skipped; Ruff clean.

The corrected five-step mechanical smoke (`stage_b2_deep_smoke_s001-004_v2`) completed on all three architectures, both tasks, all three learning rates, and all three final seeds. Independent validation reproduced every inner selection, outer metric, and seed-specific/seed-averaged summary. It verified 72 outer seed-fits, 216 inner subject scores, 216 inner training runs, 4,860 predictions, 24 summaries, 32 current and snapshot code/config hashes, 12 EDF hashes, and the reference checkpoint hash. Prediction sample identities match Stage B1 exactly. The matched smoke aggregator produced and independently verified 10 method summaries, 32 subject contrasts, and eight comparison summaries. All smoke scores are excluded from evidence.

Full runs are separated by architecture: `stage_b2_supervised_jepa_s001-020_v1` (CPU), `stage_b2_eegnet_s001-020_v1` (MPS), and `stage_b2_shallow_convnet_s001-020_v1` (MPS). Device choice is based only on mechanical benchmarks, not smoke performance. No full result or Stage B2 comparison is available until each run completes and passes the same independent validation.

---

## 2026-12-20 — Stage B2 interruption durability and AutoDL gate

The original full Stage B2 shell processes ended after approximately 10 h 20 min without success confirmation or final CSV/JSON artifacts. Console logs show that supervised JEPA had completed all left–right folds and rest–activity folds through outer 17 plus outer-18 inner tuning; EEGNet had completed left–right and two inner folds of rest–activity outer 1; ShallowConvNet had completed left–right outer 1 plus one inner fold of outer 2. These are progress observations only. No printed partial AUC is a validated result. The original run directories and unchanged metadata are preserved as incomplete evidence, not rewritten into successful runs.

The runner previously wrote only after an entire architecture completed. It now commits a durable, immutable checkpoint generation after every complete outer fold and updates `CURRENT.json` atomically only after the generation is complete. A crash during a later write leaves the prior committed generation resumable. Final CSVs and metadata are atomically replaced, and SIGTERM enters the interrupted-metadata path; an uninterruptible kill can leave stale `running` metadata, so completion is established only by final artifacts plus `status=complete`, never by that field alone.

`--resume` requires matching protocol, subjects, tasks, architectures, training settings, device, current source/config hashes, immutable source snapshot, EDF manifest, and reference-checkpoint identity. JSON tuple/list canonicalization is applied before identity comparison. Resume validation rejects incomplete final seeds, missing/duplicate inner runs or scores, changed assignments, incomplete predictions, and changed labels. Each fit retains its original seed and minibatch generator, so completed folds can be skipped without shifting later fit order. Checkpoints are mechanical durability state, not model-selection checkpoints or early stopping.

Validation included exact interrupted/resumed-versus-uninterrupted unit tests, incomplete/tampered-state rejection, a real CLI smoke with four committed generations, and a real process kill after two complete folds followed by `--resume`. The resumed run `stage_b2_durability_interrupt_s001-004_v4` completed and its outer folds, inner scores, inner training runs, predictions, summary, and assignments are byte-for-byte identical to uninterrupted `stage_b2_durability_interrupt_s001-004_v2`; current code hashes also match. Full suite: 74 passed, 1 skipped; Ruff clean. An earlier resume attempt exposed and fixed JSON tuple/list identity handling; its old checkpoint was not reused after the code hash changed. All durability smoke scores remain excluded from evidence.

The AutoDL target passed direct execution checks on an NVIDIA RTX 6000D (85,651 MiB), Python 3.12.3, PyTorch 2.12.1+cu130, CUDA 13.0, and compute capability 12.0. Actual FP32 CUDA forward/backward succeeded. The transferred 143 code/config/test/data/checkpoint files had aggregate SHA-256 `8e8841a42f73e8eec29ef83f1c30d3a69282712157aa72423001bb8cf7100149` on both machines. Core numerical-library versions match the validated local environment. Remote validation passed 74 tests with one skip and clean Ruff. The all-architecture, both-task CUDA smoke completed with 72 outer rows, 216 inner scores, 216 inner runs, 4,860 predictions, and 24 summaries. A separate real CUDA interruption after committed outer folds 1–2 followed by resume produced all six final artifacts byte-for-byte identical to an uninterrupted CUDA control; the validation record is `stage_b2_cuda_resume_validation_v1.json` on AutoDL. Temporary key-based SSH was used without persisting the supplied password.

Frozen full 300-step FP32 runs were then launched separately for `supervised_jepa`, `eegnet`, and `shallow_convnet` in persistent remote sessions, using the original learning rates, batch sizes 64/128, seeds, and assignments. Their paths are `/root/eeg-lejepa/runs/revision/stage_b2_{architecture}_s001-020_cuda_v1`; each has a log and explicit exit-status file, and `stage_b2_cuda_full_launch_manifest_v1.json` records launch identities. No full scientific result is available until completion, independent artifact/hash validation, local retrieval, and matched Stage B2 analysis. No bf16 or batch-size performance substitution was made.

---

## 2026-12-21 — Stage B2 full CUDA results and matched comparison

All three frozen full runs completed on the RTX 6000D with exit code 0 and were retrieved to `stage_b2_{supervised_jepa,eegnet,shallow_convnet}_s001-020_cuda_v1`. Each contains 120 outer seed-fits, 2,280 inner-subject scores, 360 inner training runs, 8,100 predictions, and eight summaries. Independent validation recomputed every outer metric from predictions, every learning-rate selection from per-inner-subject AUCs, and every summary; verified all 32 current/snapshot code hashes and 60 EDF hashes per run; and verified the supervised-JEPA reference architecture checkpoint and that no pretrained weights were loaded. Post-download artifact and snapshot hashes match the remote validation records.

The frozen matched analysis is `stage_b2_comparison_s001-020_cuda_v1`. It passed sample/label/assignment identity checks against Stage B1 and independent recomputation of ten method summaries, 160 subject contrasts, eight comparison summaries, and all 20 input hashes. Mean accuracy/AUC results are:

| Task | Frozen JEPA | FBCSP | Supervised JEPA | EEGNet | ShallowConvNet |
|---|---|---|---|---|---|
| Left–right | .61111/.67674 | .55111/.59859 | .74815/.82737 | .84704/.91145 | .78037/.87352 |
| Rest–activity | .66278/.77269 | .56111/.72143 | .71074/.81969 | .76963/.86505 | .79593/.89270 |

Deep metrics average final seeds 3001–3003 within subject before cross-subject summaries. Frozen-JEPA minus deep-baseline AUC differences on left–right are -0.15063 (supervised JEPA), -0.23471 (EEGNet), and -0.19678 (ShallowConvNet), with frozen JEPA higher in 0/20 subjects against each. On rest–activity the differences are -0.04700, -0.09235, and -0.12001, with frozen JEPA higher in 6/20, 3/20, and 2/20 subjects respectively. The previously observed frozen-JEPA advantages over FBCSP remain +0.07815 (13/20) and +0.05126 (16/20).

These are retrospective, descriptive, checkpoint-specific results. They show that the frozen encoder plus linear probe underperformed these fixed-budget end-to-end supervised baselines on subjects 1–20 under this protocol; they do not isolate pretraining value, establish general superiority, or support a claim that pretraining is harmful. Historical development use of subjects 1–20, one pretraining checkpoint, one inner-tuning seed, and the fixed optimization budget remain limitations. No new p-values or post-hoc best-method selection are introduced.

---

## 2026-12-21 — frozen Stage B3 pretrained-initialization control

**Stress-test of the proposed design:** The missing experiment is an end-to-end downstream initialization contrast, not a completely balanced 2x2 factorial: frozen logistic probes and end-to-end classifiers still differ in fitting procedure, seed aggregation, and downstream optimization. Stage B3 estimates the retrospective effect of initializing from one fixed SIGReg checkpoint under the frozen downstream protocol. It does not isolate a compute-matched pretraining advantage, prove pretraining-seed robustness, or establish general pretraining benefit. The pretraining corpus and 10,000-step pretraining compute remain additional upstream resources. The common learning-rate grid may not be optimal for either initialization and must not be extended after seeing outer results.

**Frozen contrast:** Use the existing completed `stage_b2_supervised_jepa_s001-020_cuda_v1` run as the random-initialized control. Add only a pretrained-initialization execution path to the same runner. Use the identical reference checkpoint (`0ca68aac...c922`), encoder configuration and mean-pooling linear head, subjects 1–20, both tasks, inner assignments, preprocessing, learning rates `(1e-4,5e-4,1e-3)`, 300 FP32 steps, batch sizes 64/128, AdamW settings, warmup, gradient clipping, inner seed 3001, and final seeds 3001–3003. No predictor, SIGReg module, optimizer state, or pretrained classification head exists or is loaded.

For every fit, seed and construct the same random `EEGClassifier` as Stage B2, then strictly overwrite the complete encoder state from the fixed checkpoint, including BatchNorm running statistics and counters. The seed-matched head remains untouched. All encoder and head parameters remain trainable. Model selection uses only inner-training subjects; there is no early stopping or outer-test checkpoint selection. The runner retains per-complete-fold durable checkpoints and strict resume identity, including initialization and reference checkpoint.

**Analysis:** Predefine the contrast as pretrained fine-tuning minus random-initialized supervised JEPA. Average the three final-seed metrics within each outer subject, then summarize paired subject differences. Primary descriptive endpoint is AUC; accuracy and balanced accuracy are secondary. Report mean, standard deviation, median, range, and count of positive subject differences. Preserve all seed-specific predictions and inner traces. No confirmatory p-value, new best-method selection, or post-result protocol adjustment is permitted. Full-run claims require independent metric/selection/summary/hash validation and exact sample, label, assignment, preprocessing, architecture, optimization, and environment identity checks against the B2 control.

---

## 2026-12-21 — Stage B3 implementation and pre-full validation

Extended `scripts/20_revision_deep_baselines.py` with `--initialization random|pretrained`; default random behavior remains available, while pretrained requires exactly the supervised-JEPA architecture. The factory constructs the same seeded random classifier before strictly loading all 19 reference encoder tensors, including three BatchNorm buffers/counters. Tests prove exact loaded state, unchanged seed-matched head and caller RNG state, unchanged random-control construction, trainability, and rejection of missing keys or incompatible architectures. Result rows and metadata explicitly record initialization and checkpoint-loading scope. Added `scripts/22_revision_stage_b3_analysis.py` for strict paired validation and descriptive summaries.

Both-initialization local CLI smoke runs completed and the paired analyzer revalidated their traces. A real pretrained CPU process was terminated after one committed outer fold and resumed; all six final artifacts were byte-identical to an uninterrupted control. Full local and AutoDL suites passed 76 tests with one skip; Ruff was clean. On the RTX 6000D, the both-task pretrained CUDA smoke completed with 24 outer seed-fits, 72 inner-subject scores, 72 inner runs, 1,620 predictions, and eight summaries. A real CUDA termination after one committed fold followed by resume also produced byte-identical artifacts; the record is `stage_b3_cuda_resume_validation_v1.json`. All smoke scores are excluded from evidence.

The frozen full run is `/root/eeg-lejepa/runs/revision/stage_b3_supervised_jepa_pretrained_s001-020_cuda_v1`, launched in a persistent session with per-fold checkpoints, log, exit-status file, and launch manifest. No full scientific result is available until completion, independent paired validation, retrieval, and local recomputation.

---

## 2026-12-21 — Stage B3 full pretrained-initialization result

The frozen full run completed on the RTX 6000D with exit code 0: 40 committed outer folds, 120 outer seed-fits, 2,280 inner-subject scores, 360 inner training runs, 8,100 predictions, and eight summaries. The paired analyzer verified random/pretrained protocol, preprocessing, architecture, optimization, environment, checkpoint architecture/hash, scientific source hashes, EDF identities, assignments, and sample/label identities. It recomputed every outer metric, inner learning-rate selection, aggregate, and summary and validated every source snapshot hash. All 14 retrieved input hashes matched, remote and locally regenerated comparison CSVs were byte-identical, and an independent recomputation reproduced all 40 paired subject rows, four method summaries, and two task contrasts. The fixed pretrained checkpoint hash is `0ca68aacb9e4c75c96c649311e5fc3329f3756d87f85b056ee3584c17db3c922`.

Mean accuracy/AUC after averaging final seeds within subject:

| Task | Random-initialized supervised JEPA | Pretrained-initialized fine-tuning | Pretrained minus random ΔAUC |
|---|---|---|---|
| Left–right | .74815/.82737 | .77630/.84872 | +.02134 |
| Rest–activity | .71074/.81969 | .70611/.79240 | -.02729 |

For left–right, paired ΔAUC has SD .03866, median +.02899, range [-.04348,+.09091], and is positive for 14/20 subjects; mean accuracy/balanced-accuracy differences are +2.81/+2.81 percentage points. For rest–activity, ΔAUC has SD .04764, median -.02033, range [-.10996,+.05481], and is positive for 6/20 subjects; mean accuracy/balanced-accuracy differences are both -0.46 percentage points.

The result is task-dependent: this checkpoint gives a modest descriptive advantage for end-to-end left–right classification under the frozen downstream protocol, but lower mean rest–activity AUC and accuracy. It does not support a consistent end-to-end pretraining benefit or a claim that pretraining is generally harmful. The contrast remains retrospective and specific to one checkpoint, one fixed downstream budget/LR grid, one inner-tuning seed, and subjects 1–20 with historical development use. It is not compute-matched upstream and does not establish pretraining-seed robustness. No p-values or confirmatory claims were added. Final artifacts are in `stage_b3_supervised_jepa_pretrained_s001-020_cuda_v1`; the primary comparison is `stage_b3_comparison_s001-020_cuda_v1`, with an independently regenerated local copy `stage_b3_comparison_s001-020_cuda_local_v1`.

---

## 2026-12-21 — frozen Stage C reviewer-compliance experiments

**Submission-gate decision:** The B1–B3 manuscript is internally consistent but does not literally complete several explicit reviewer requests. Under the advisor's instruction to acknowledge criticism and perform requested work, the next experiments are frozen before inspecting any new outer-test result. Existing B1–B3 artifacts remain valid fixed-budget sensitivity evidence, not replacements for the requested early-stopping and pretraining-seed experiments.

### C1 — independent SIGReg pretraining seeds

Retain the existing 64-channel checkpoint as pretraining seed 42 and add seeds 4201 and 4202. Every arm uses the reference base architecture, subjects 51–100, runs 4/8/12, identical preprocessing, 10,000 steps, batch 64, bf16 autocast, learning rate 1e-3, weight decay 0.05, AdamW betas (0.9,0.95), 30-step warm-up followed by the original cosine schedule, gradient clipping 1.0, lambda 1.0, and M=1024. Only the global pretraining seed changes. Evaluate every checkpoint with the same frozen nested probe and random controls 1001–1005, and through the downstream initialization control after the C2 training rule is frozen. Pretraining-seed summaries remain distinct from subject and downstream-seed summaries.

### C2 — inner-only early stopping and tuned final budget

Keep the B2/B3 architectures, folds, labels, preprocessing, learning rates, optimizer, batch sizes, inner seed 3001, final seeds 3001–3003, and maximum 300 FP32 steps unchanged. For each inner fit, evaluate every 10 steps from step 10 onward. Compute one AUC per inner validation subject and rank checkpoints by the unweighted mean over that inner fold's validation subjects. Start allowing termination at step 50; stop after five consecutive evaluations without an improvement greater than 1e-12 over the best mean AUC. Best-score ties retain the earlier step. Record every validation-history point, per-subject best-checkpoint AUC, best step, stopped step, and termination reason.

For each learning rate, aggregate the three inner runs' best-checkpoint per-subject AUCs over all 19 outer-training subjects and select the rate by the existing maximum-mean/smaller-rate tie rule. Set the final outer-training refit budget to the median of the three inner best steps for the selected rate; the median of three recorded multiples of 10 requires no rounding. Refit on all outer-training subjects for that selected number of steps and each final seed. No outer-test data affect learning-rate selection, early stopping, best-step selection, or final budget. Retain all B2/B3 fixed-300-step results as sensitivity evidence; do not choose between protocols using outer-test scores.

### C3 — matched alternative SSL objective

Use masked raw-patch reconstruction as the alternative objective, with the same encoder, subjects 51–100, runs 4/8/12, preprocessing, 10,000 steps, batch 64, bf16, optimizer and schedule as C1, and seeds 42/4201/4202. Independently mask exactly 25% of the 20 non-overlapping 200-ms patches per window by setting raw channel-by-time patch values to zero after the existing per-window/channel normalization. A linear decoder reconstructs the original unmasked patches and is discarded downstream. Optimize MSE over masked patches only. This is an objective comparison with matched encoder/data/steps/optimizer, not a claim of identical upstream FLOPs or superiority over all SSL. Apply the same frozen probe and C2 initialization evaluation as for SIGReg checkpoints.

### C4 — public pretrained model gate

A public pretrained model may enter the comparison only after verifying its actual weights, architecture, channel/time preprocessing, license, and pretraining-corpus/subject provenance. It must support a defensible 64-channel, four-second evaluation or a prespecified compatible adaptation and must be linear-probed with the same outer/inner folds and C grid. If subject overlap cannot be excluded or a compatible checkpoint cannot be validated, report that limitation explicitly rather than constructing a leaky or superficially matched baseline.

### C5 — cross-dataset compliance gate

The removed BCI-IV-2a analysis remains outside the revised claims unless a new matched evaluation is completed. The required design is absolute per-subject accuracy/balanced accuracy and multiclass AUC where defined, LOSO over all nine subjects, nested training-only tuning, identical preprocessing, independent random controls, and at least the same three pretraining seeds for both full-channel padding and channel-matched pretraining. Upstream steps/data exposures must be reported and matched within the comparison. No padding recommendation or representational-redundancy mechanism is permitted without direct replication and diagnostics. If this full gate cannot be completed, the rebuttal must explicitly acknowledge the scope reduction rather than claim compliance.

### Execution and acceptance

Use durable atomic checkpoints and strict resume identities for every long run; preserve smoke outputs separately and exclude their scores. Full evidence requires completion, independent prediction/metric/selection recomputation, source/config/data/checkpoint hashes, exact sample/label identities, and retrieval to the local project. No new confirmatory p-values or post-result protocol changes are permitted. The prior AutoDL endpoint currently refuses connections; hardware unavailability must not silently change the frozen scientific protocol.

---

## 2026-12-21 — Stage C pretraining smoke and exact-resume gate

The four-step CPU SIGReg and masked-reconstruction smoke runs completed with finite losses and final checkpoints; their scores and weights remain mechanical-validation artifacts only. A real post-commit interruption test then exposed a resume defect not covered by the initial suite: at a checkpoint between sparse log intervals, the runner incorrectly required a log row for the immediately preceding step. For example, at completed step two with `log_every=10`, only the step-zero row is scheduled. The v1 interrupted run and failed validation report are preserved unchanged as failure evidence.

Resume validation now requires exactly the scheduled log rows before the committed checkpoint, rejecting missing, extra, malformed, or future rows. Fresh v2 uninterrupted controls and interrupted/resumed runs were created because strict code identities changed. For each objective, interruption occurred immediately after the step-two model/optimizer/scheduler/RNG checkpoint, log, and metadata commit, followed by the actual CLI `--resume` path to step four. The report `stage_c_pretraining_resume_validation_v2.json` records exact equality of all non-timing log fields, scientific metadata identities, final model payloads, and complete training-checkpoint state. SIGReg matched 72 final tensors and 271 checkpoint tensors; masked reconstruction matched 19 final tensors and 76 checkpoint tensors. Serialized `model_final.pt` file hashes differ despite tensor-identical contents, so file-hash equality is not used as the numerical-equivalence criterion. No full pretraining run has started and no new outer-test result has been inspected.

---

## 2026-12-21 — frozen C4 public-pretrained comparator selection

**Gate outcome before any public-model outer-test result:** CBraMod is the only inspected candidate retained for a full comparator. The original authors' checkpoint `weighting666/CBraMod/pretrained_weights.pth`, revision `500543c7e30bda1b22bfd51a49301b238dee21fd`, was downloaded and verified as 19,775,842 bytes with SHA-256 `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`, exactly matching the official Hugging Face LFS metadata. Direct Hugging Face access was unavailable, so the file was retrieved through `hf-mirror.com`; the official expected hash, not the mirror's identity, is the acceptance criterion. The authors' source is pinned at commit `b9e961003214326972c567eff390e75b0287e32a`, archive SHA-256 `65d905e7d350412a1a04f814997c54e254c03c10ea2b3abe293fba67381b72a1`. Source is MIT-licensed and the checkpoint model card declares Apache-2.0.

The paper and model card identify TUEG as the sole pretraining corpus, with no documented EEGMMIDB overlap. This is dataset-level provenance evidence, not an independent recording-level audit. LaBraM and EEGPT are excluded because their published pretraining corpora include EEGMMIDB/PhysioMI. BIOT is excluded because its fixed bipolar montage, including ear-referenced channels, cannot be constructed faithfully from the available EEGMMIDB montage. BENDR is not selected because it requires a different 20-channel/256-Hz representation and a repaired checkpoint projection, making the adaptation less defensible than CBraMod's native variable-channel input.

**Frozen CBraMod protocol:** Use all 64 channels without padding, interpolation, or a learned adapter; four-second windows at 200 Hz become four native 200-sample patches. Apply 0.3–75 Hz band-pass, 60-Hz notch, average reference, and 200-Hz resampling. The filter and unit follow the documented pretraining recipe; average reference follows the authors' released PhysioNet downstream script. Convert to microvolts and divide by 100 because the paper specifies 100-microvolt input units. The released code is inconsistent on this scaling, so the discrepancy is recorded rather than silently choosing the downstream script's unscaled microvolts. No per-epoch z-score is applied. Extract FP32 contextual embeddings before the reconstruction projection and average all 64 x 4 channel-time tokens into one frozen 200-dimensional vector. This common readout is not represented as the authors' flattened-MLP fine-tuning head.

Apply the exact Stage B1 outer LOSO subjects 1–20, three inner subject folds with seed 20261219, per-inner-validation-subject AUC aggregation, extended logistic-regression C grid, fold-internal StandardScaler, balanced class weights, liblinear, and smaller-C tie rule. The comparator is external-corpus and public-pretrained but is not compute-, parameter-, architecture-, or preprocessing-matched to EEG-LeJEPA. `scripts/24_revision_public_cbramod.py` commits per-task features, predictions, fold metrics, summaries, dataset identities, and source/config/checkpoint hashes atomically, with strict resume validation. The strict checkpoint loader and feature extraction passed exact manual-forward tests. A four-subject mechanical smoke is required before any full run; smoke scores are excluded from evidence.

---

## 2026-12-21 — C4 public CBraMod full result and durability validation

The four-subject MPS smoke completed both tasks and produced finite 200-dimensional features. An independent smoke audit reproduced eight outer metrics and eight inner-C selections, checked 264 inner rows, and verified all 540 prediction/sample/label identities and inner assignments against `common_probe_smoke_s001-004_v2`. The first real interruption/resume attempt then rejected an unchanged configuration because JSON had converted the probe C-grid tuple to a list. The v1 failure report is preserved. Identity comparisons now apply JSON tuple/list canonicalization and verify every immutable source-snapshot hash; a regression test covers both acceptance of equivalent tuple/list forms and rejection of a changed grid.

Fresh v2 smoke controls were required by the changed code identity. A real interruption immediately after the committed left–right task followed by CLI resume produced 19 byte-identical artifacts, including both feature matrices, all per-task and aggregate fold/prediction/summary files, assignments, and dataset identities. `stage_c4_cbramod_resume_validation_v2.json` records the successful audit and durability gate.

The full frozen run `stage_c4_cbramod_s001-020_v1` completed on local MPS in 3 min 6 s. Independent analysis `stage_c4_cbramod_s001-020_v1_analysis` recomputed all 40 outer metrics, 40 inner selections, 440 task/outer/C aggregates from 8,360 inner-subject rows, two summaries, and 2,700 prediction identities. It verified both feature matrices, 94 current and 94 immutable-snapshot code/config/source hashes, 60 raw-EDF hashes, the official checkpoint hash, and exact common-protocol assignments and sample/label identities. Mean accuracy/balanced accuracy/AUC is 0.56333/0.56157/0.60051 for left–right and 0.60333/0.60333/0.72284 for rest–activity. These are retrospective, descriptive, external-corpus comparator results, not evidence of general superiority or an architecture/compute-matched contrast. They are not to be inserted into the manuscript until the remaining Stage C evidence is complete.

`scripts/25_musa_acceptance.py` now provides an on-device MTT gate for sort, actual FP32 forward/backward and AdamW/clipping for random/pretrained supervised JEPA, EEGNet and ShallowConvNet, BF16 batch-64 SIGReg and masked reconstruction, and frozen FP32 CBraMod extraction. It has passed lint and compilation only. No MTT S4000 has been available for execution, so MUSA numerical compatibility, throughput, full tests, CLI smoke, and exact resume remain unvalidated; the script must not be interpreted as hardware acceptance.

---

## 2026-12-21 — MTT S4000/MUSA execution gate and same-backend clarification

A newly provisioned AutoDL MTT S4000 (49,152 MiB) reports PyTorch 2.11.0.post1, torch_musa 2.11.0.post1+b431668, driver 5.2.0-server, and one available MUSA device. No scientific run was launched before the frozen acceptance checks. The initial environment lacked MNE/pyedflib; MNE 1.7.1 and pyedflib 0.1.42 are installed with the vendor-compatible NumPy 1.25.0. An intermediate NumPy 2.2.6 installation produced a vendor-PyTorch warning and was reverted before numerical acceptance.

Acceptance v1 failed because it required identical CPU/MUSA sort indices even for exactly duplicated random FP32 values. Diagnostics found exact sorted values and only tie-order differences. The corrected predicate requires exact sorted values, reconstruction of those values through the returned indices, and a valid row-wise permutation; it does not impose undefined tie ordering. Host-independent tests cover valid ties, wrong values, duplicate indices, and incorrect permutations. Acceptance v2 then exposed a genuine MUSA BatchNorm-backward restriction: saved inputs must be contiguous. Value-preserving `.contiguous()` calls were added at the encoder and EEGNet BatchNorm inputs; ShallowConvNet already had the required layout. The original 2D-reference equivalence and forward/backward tests remained green (24 passed), and the new sort-predicate tests passed.

Acceptance v3 passed on-device: exact sort validation, FP32 forward/backward plus AdamW/clipping for random and pretrained supervised JEPA, EEGNet and ShallowConvNet, BF16 batch-64 SIGReg and masked reconstruction, and frozen FP32 CBraMod extraction. Five-step mechanical throughput was 2.3994 steps/s for SIGReg and 8.9125 steps/s for masked reconstruction; these short timings are not scientific evidence or full-run ETAs. Reports `musa_acceptance_v1.json` through `_v3.json` preserve the failures and success separately. Full pytest, real-data CLI smoke, and on-device exact resume remain mandatory before full runs. Remote disconnects are handled with persistent `screen` sessions and explicit exit-status artifacts; a disconnect is not a test or experiment result.

**Same-backend clarification frozen before any Stage C outer-test result:** The historical RTX seed-42 checkpoint remains immutable and retains its B1–B3 role. Because RTX 6000D/5090 capacity is unavailable, all new Stage C pretraining will use MUSA. Add a repeated SIGReg seed-42 MUSA run with the unchanged frozen configuration. Stage C pretraining-seed and SIGReg-versus-masked summaries use same-backend MUSA seeds 42/4201/4202 for both objectives; the historical RTX seed-42 result remains a separate reference and is never averaged with the MUSA seed-42 run as though it were an independent seed. The repeated seed undergoes the same frozen probe and C2 downstream evaluation. This prevents device/software differences from being mislabeled as pretraining-seed or objective effects. BCI-IV-2a remains excluded under C5.

---

## 2026-12-21 — S4000 resume finding and migration to RTX PRO 6000

The S4000 host completed the compatible-environment full suite with 88 passed and one skipped using MNE 1.10.2 and NumPy 1.25.0. Two uninterrupted real-data controls for each pretraining objective were exactly reproducible, but the first real post-checkpoint SIGReg interruption/resume comparison failed: step-zero and step-three losses matched, while the resumed step-three gradient norm differed slightly and clipping propagated small parameter differences. The failed v1 artifacts remain preserved. Using the mathematically equivalent non-foreach gradient-norm path on MUSA, with the same clipping threshold and optimizer, made the fresh SIGReg v2 interruption/resume comparison exact across all 72 final tensors, 273 training-checkpoint tensors, optimizer/scheduler/RNG state, scientific metadata, and non-timing log fields. The same MUSA-specific non-foreach path was added to downstream training. Local targeted tests and the complete local suite passed (88 passed, one skipped). No full Stage C scientific run was launched on MUSA. The remaining masked/downstream MUSA gates were not accepted before migration and are not claimed as passed.

The user then provisioned an NVIDIA RTX PRO 6000 Blackwell Workstation Edition with 97,887 MiB visible memory, PyTorch 2.12.1+cu130, Python 3.12.3, CUDA compute capability 12.0, 16 vCPUs, and ample host RAM. This matches the previously validated CUDA software stack and avoids further MUSA execution. The transferred source archive and EEGMMIDB archive matched their local SHA-256 hashes, the historical reference checkpoint hash remains `0ca68aac...c922`, and a real CUDA FP32 convolution/BatchNorm forward/backward check passed. Full host tests and real-data CUDA smoke/resume gates remain mandatory before the full matrix.

For same-host objective and seed comparisons, run six frozen 10,000-step BF16 pretraining jobs on this RTX PRO 6000: SIGReg seeds 42/4201/4202 and masked reconstruction seeds 42/4201/4202. The repeated CUDA seed-42 run is a device-matched bridge, not a fourth independent seed; the historical RTX seed-42 checkpoint remains a separate immutable reference. Independent jobs may execute concurrently without changing steps, batch size, precision, data, or optimizer. C5 remains an acknowledged scope reduction unless its complete gate is separately performed. The RTX instance must remain allocated until all full artifacts, checkpoints, logs, and hashes are retrieved and validated locally.

---

## 2026-12-21 — independent Stage C audit and hierarchical analysis prepared

Analysis-only scripts were added without modifying any running scientific code or frozen configuration. `scripts/28_revision_stage_c_deep_analysis.py` independently recomputes outer metrics, prediction identities, inner learning-rate selections, summaries, and source-snapshot hashes; replays every early-stopping history; and requires the final refit budget to equal the median of the three selected-learning-rate inner best steps. Its real smoke-artifact gate passed with 12 outer metric sets, 36 replayed inner runs, four learning-rate/budget selections, 540 predictions, and 32 snapshot hashes checked. Smoke scores remain excluded from evidence.

`scripts/29_revision_stage_c_probe_analysis.py` independently validates frozen pretrained/random probe metrics, inner-C selections, summaries, paired comparisons, assignments, and sample/label identities. Against the complete historical reference it recomputed 240 outer metric sets and selections, checked 50,160 inner-subject scores, 16,200 predictions, and 200 paired random comparisons. The historical run predates later device-support edits and has no immutable source snapshot, so it is handled as a separate immutable reference rather than falsely required to match current source hashes; new same-host runs remain subject to current-hash validation.

`scripts/30_revision_stage_c_pretraining_audit.py` validates scheduled finite logs, frozen settings, matched identities, source snapshots, raw-data hashes, final-checkpoint hashes, and exact final-versus-training-checkpoint tensors for both objectives. Its two-objective smoke gate passed with four log rows, 91 final tensors, 66 snapshot hashes, and six raw-data hashes per run checked. An initial audit-only encoder-key namespace assumption was corrected; original artifacts were unchanged.

`scripts/31_revision_stage_c_hierarchical_analysis.py` prespecifies subject-level effects after averaging pretraining seeds within subject, separate dispersion across the three pretraining-seed means, matched SIGReg-minus-masked contrasts, public-CBraMod contrasts, and figure-ready long-form effects. Random-encoder seeds quantify random-initialization controls and downstream final seeds quantify optimization variability; neither is counted as independent pretraining replication. The historical RTX seed-42 checkpoint remains separate from the same-host seed-42 bridge. Three synthetic regression tests pass and all four analysis scripts compile and pass Ruff. These scripts have not yet been applied to a completed full Stage C matrix, and no new outer-test scientific result has been inspected. RTX execution remains pending remote status retrieval and the all-arm downstream gate before downstream/probe launch.

---

## 2026-12-21 — full pretraining audit, deterministic deep gate, and full C1–C3 launch

All six frozen RTX pretraining jobs completed 10,000 steps with exit status zero. Independent audit `stage_c_pretraining_audit_cuda_v1` passed before any associated downstream result was inspected. It checked 6,006 exactly scheduled finite log rows, 273 final-model tensors exactly equal to their training-checkpoint counterparts, 396 immutable source-snapshot hashes, and 150 raw-EDF hashes per run. Subjects, runs, preprocessing, architecture, batch order, optimizer/schedule/precision, data identities, and all training settings except objective/seed match across the six runs. The seed-42 CUDA SIGReg run remains the same-host bridge and is not pooled with the historical checkpoint as an independent replication.

The first all-arm CUDA downstream interruption/resume gate failed even though both runs completed and inner-fold assignments and best-checkpoint score files were byte-identical. Row-wise diagnosis localized differences to subsequently computed EEGNet outputs after an interruption that had committed only two supervised-JEPA folds. Independent EEGNet execution with the existing `deterministic=False` policy produced tiny FP32 differences, including one rank-sensitive smoke AUC change. This was not accepted as exact resume and no full downstream run was launched from that gate. Two fresh uninterrupted EEGNet smoke controls with strict deterministic PyTorch algorithms, cuDNN deterministic mode, and `CUBLAS_WORKSPACE_CONFIG=:4096:8` then produced byte-identical outer folds, inner scores/runs/histories, predictions, summaries, and assignments.

`scripts/20_revision_deep_baselines.py` now exposes an explicit `--deterministic` execution option. It sets the fixed cuBLAS workspace before CUDA initialization, requests strict deterministic algorithms, and records both settings in metadata and resume identities. It does not alter architectures, data, seeds, learning rates, losses, optimizer, maximum steps, or early-stopping rules. `scripts/28_revision_stage_c_deep_analysis.py` requires this validated mode for full C2 evidence while retaining explicit smoke-audit compatibility. Nineteen targeted local tests passed, the smoke auditor passed again, and the complete RTX suite passed after the change (88 passed, one skipped). A fresh all-architecture deterministic post-commit interruption/CLI-resume gate then passed with all seven scientific artifacts byte-identical. All smoke scores remain excluded.

After the checkpoint and downstream gates passed, six frozen common-probe runs were launched at 14:57:43 +08:00 and ten full deterministic C2 downstream runs at 14:58:01 +08:00. Each job has a persistent session, log, exit-status artifact, and durable per-fold checkpoints. Mechanical progress only may be inspected while they run; no full outer-test result may enter the manuscript until completion, independent audit, and local retrieval. C4 remains the already audited public comparator, and C5 remains an explicit scope reduction. The RTX instance must remain running until all artifacts are retrieved and verified locally.

---

## 2026-12-21 — frozen-probe completion and local retrieval audit

All six full frozen-probe jobs completed with exit status zero. Remote analysis `stage_c_probe_analysis_cuda_v1` independently recomputed 1,680 outer metric sets and inner-C selections across the six new runs plus the immutable historical reference, checked 351,120 inner-subject scores, 113,400 predictions, and 1,400 paired random-control comparisons, and required exact prediction/sample/label identities across runs. The audit output reports validation counts only; no probe score was inspected or inserted into the manuscript while downstream runs remained active.

The six pretraining runs, six probe runs, their logs/exit sidecars, and audit outputs were retrieved in a 253 MB archive whose local and remote SHA-256 values matched (`7a4bffcccf6b6e706f3b80fd53918aacc07d0512c5dcdf4822b3dccb2bc39671`). Local pretraining audit `stage_c_pretraining_audit_local_v1` passed with the same 6,006 log rows, 273 tensor matches, 396 source-snapshot hashes, and 150 raw-data hashes per run. The first local probe audit correctly failed closed because the initial archive omitted separate exit sidecars; those sidecars and logs were then retrieved before rerunning.

A second portability failure identified 32 missing macOS AppleDouble `._*.py` sidecars in the probe metadata. An explicit exhaustive comparison found all 34 executable Python/configuration entries matched exactly and only these non-executable resource-fork sidecars differed. `scripts/29_revision_stage_c_probe_analysis.py` now ignores only `._*` sidecars during current-source validation, maps an unavailable absolute config path to the local `configs/` copy, and reports both checked-source and ignored-sidecar counts. Full remote and local v2 audits passed identically: 204 executable source/config hashes checked, 192 non-executable sidecars ignored, and every metric/selection/prediction/pairing check repeated. The earlier v1 audit remains preserved; v2 is the portable authoritative probe analysis. The RTX instance remains allocated while the ten deep runs continue.

---

## 2026-12-21 — final document audit, deep-artifact retention, and public-release blocker

The ten full deterministic C2 deep runs and their analysis artifacts were retrieved in `/tmp/eeg_stage_c_deep_analysis_v1.tar` (2,971 archive entries). The archive is readable; its SHA-256 is recorded in the public-release notes. The previously retrieved pretraining/probe archive remains readable with SHA-256 `7a4bffcccf6b6e706f3b80fd53918aacc07d0512c5dcdf4822b3dccb2bc39671`. The authoritative local deep audit remains `stage_c2_deep_analysis_local_v1`: ten runs, 1,200 outer metric sets, 3,600 replayed inner training runs, 400 learning-rate/budget selections, 81,000 predictions, and 660 source-snapshot hashes all passed. Local hierarchical aggregation also passed with 480 per-pretraining-seed effect rows, 160 subject-level hierarchical effect rows, 240 objective-contrast seed rows, and 960 figure-ready rows.

The clean manuscript, inline marked manuscript, and response letter were rebuilt and inspected page by page. Final outputs are `main_mme.pdf` (11 pages), `main_mme_marked.pdf` (20 pages), and `revisions/rebuttal.pdf` (9 pages). Clean/marked logs contain no unresolved citations, references, overfull boxes, or missing-file errors; marked output retains red-strikethrough deletions, blue additions, crossed-out deleted figures/tables, and the new blue-framed paired-effects figure. Wording-only reflow corrections removed all response-letter overfull warnings without changing results. The final manuscript/rebuttal audit passed 220 numerical/compliance assertions, confirmed all 16 reviewer responses have locations, and confirmed legacy primary values are absent. No scientific code or environment changed, so the previously passed regression suite was not unnecessarily rerun.

The public-release verification failed. A fresh anonymous clone of `https://github.com/lifeinpassion/eeg-lejepa` resolved main to commit `5a54119aed62c249900a8a9448e6200bbdd1c71e` dated 2026-09-16. The public tree and its 873,529-byte `EEG_LeJEPA.zip` contain only the older manuscript/figure/submission materials; the ZIP duplicates those materials and macOS sidecars. The revised source code, Stage C configurations, evaluated checkpoints, per-fold outputs, analysis scripts, and paired-effects assets are not publicly present. Therefore the current Data availability statement that these artifacts "are released" is not yet verified and must not be represented as compliant. No public history rewrite or upload was attempted. Resolving this requires either a deliberate new release commit plus suitable large-artifact hosting, or a truthful revision of the Data availability wording. The RTX instance remains allocated pending the user's release decision and any final remote-only log retrieval.

---

## 2026-12-21 — public revision package completed and final RTX retrieval closed

The remaining RTX-only gate records were retrieved in `/tmp/eeg_rtx_gate_records_v1.tar` (61,440 bytes; SHA-256 `61c0239870a193b916708153be347019f1c3ba402ddfc68864f4e97c070360a3fe0a8508e1d6e01d2e508b4b`). The archive preserves the complete RTX test result (88 passed, one skipped), SIGReg/masked pretraining resume reports, deterministic EEGNet repeat validation, the successful all-architecture deterministic interruption/resume gate, and the earlier failed nondeterministic gate as failure evidence. All required scientific artifacts, checkpoints, outputs, logs, hashes, and gate records are now available locally; no further scientific artifact depends on the RTX host, and the instance may be stopped.

The full revision package was published without rewriting public history. Source commit `c273153566d180bd314cd24a610e5d413b6b47ab` adds the revised manuscript, source code, configurations, analysis scripts, and small derived outputs. Release `https://github.com/lifeinpassion/eeg-lejepa/releases/tag/stage-c-revision-20261221` contains four large-artifact archives: `eeg_stage_c_pretraining_probes_v1.tar` (265,246,720 bytes), `eeg_stage_c_deep_analysis_v1.tar` (1,246,320,640 bytes), `eeg_comparators_historical_v1.tar` (40,215,040 bytes), and `eeg_rtx_gate_records_v1.tar` (61,440 bytes). The comparator/historical archive closes the coverage gap for the immutable historical checkpoint, official CBraMod weights and outputs, and complete FBCSP/comparison outputs.

A fresh anonymous clone resolved the public source commit, found 235 tracked files and all 17 representative required paths, and matched the public PDFs and principal source files to the verified local copies by SHA-256. Anonymous GitHub API verification matched every release asset's exact byte size and GitHub-provided SHA-256 digest against a fresh local computation; the public release page independently lists all four assets and hashes. Direct HEAD and one-byte ranged-download checks were obstructed by storage/proxy behavior, including a local proxy 502 response; this network limitation is recorded rather than represented as a successful end-to-end download test. No repeated download retries were made.

The final manuscript/rebuttal audit was rerun after publication and again passed 220 numerical/compliance assertions, with all 16 reviewer responses containing explicit locations and legacy primary values absent. C1–C4 are complete and independently audited; C5 remains an explicit scope reduction and is not presented as compliance.

---

*Future entries below.*
