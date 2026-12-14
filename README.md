# Chronos-style zero-shot forecasting: course-scale reproduction
Anjaneya Pant · Advanced Simulations · Final Project

## Scope and current status
This project reproduces the scaling/tokenization and probabilistic autoregressive forecasting approach of [Ansari et al. (2024)](https://arxiv.org/abs/2403.07815), using a compact GPT-2-style model trained from scratch. It is not a replication of the full published architecture, training corpus, or 42-dataset protocol. The three 50,000-step models, matched custom benchmark (2,212 forecasts), and official full-dataset benchmark (14,012 forecasts, four foundation models) completed. All 20 official model-dataset results were recovered after SSH disconnected. Model weights were transferred to the author’s laptop and checksum-verified; they are not included in this ZIP. Raw data and optimizer checkpoints are also excluded.

## Layout
- `project.py`: exact final remote implementation, including random evaluation subsampling.
- `test_project.py`, `demo.py`: original local test/demo scripts from project package.
- `artifacts/training`: original logs, settings, histories, manifest and plots for eight training runs.
- `artifacts/custom_final` and `custom_smoke`: aggregate/per-case metrics, best/worst plots and warnings/failures.
- `artifacts/official`: original official CSVs, logs, configuration, seeded wrapper and verification status.
- `artifacts/figures`: derived comparison figures; `review_results.py` recomputes aggregate relative errors without dependencies.
- `run_full.sh`: proposed reproduction driver (same main hyperparameters); `run_official_restartable.py`: optional restartable driver, not yet tested with GPU.

## Environment
Python 3.10 local WSL or Python 3.12 course VM. Use a private virtual environment. Install a compatible PyTorch build first (local tested 2.5.1+cu124; course VM used preinstalled 2.15.0+cu132). Do not replace the shared VM environment. On a new local Linux/WSL environment with a compatible NVIDIA driver:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip check
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest test_project.py -v
```
`requirements-gpu-lock.txt` is the observed remote environment, not a portable installation recipe. Exact torch/GPU-dependent numerical reproducibility is not guaranteed. Use BF16-capable CUDA for full training; CPU supports small smoke runs. Set `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`; optionally set `HF_HOME="$PWD/.hf_cache"`.

## Review recorded results without GPU or downloads
```bash
python review_results.py
```
Open `artifacts/custom_final/matched_metrics.csv`, and the best/worst PNGs. These are archived results, not newly generated forecasts.

## Offline smoke test (separate working copy recommended)
```bash
python project.py inspect
python project.py prepare --synthetic 40 --real 40 --offline
python project.py train --name mixed --mode mixed --tiny --steps 20 --batch 4 --context 128 --interval 10 --val-batches 2 --lr 0.0003
python project.py evaluate --offline --samples 20
```
Offline real data are a synthetic proxy, not TSMixup. Do not overwrite a full data directory or report smoke results as final. A tiny smoke checkpoint under `runs/mixed` must be moved before full training.

## Full experiment (fresh working copy, internet and CUDA)
```bash
python project.py prepare --synthetic 10000 --real 100000
# Optional matched 500-step pilots:
python project.py train --name pilot_lr_1e3 --mode mixed --steps 500 --batch 32 --lr 0.001 --interval 50
python project.py train --name pilot_lr_3e4 --mode mixed --steps 500 --batch 32 --lr 0.0003 --interval 50
bash run_full.sh
```
Data are downloaded from `autogluon/chronos_datasets` (streamed TSMixup subset); the GP generator is an approximation of KernelSynth. Main split is 95/5 by series, mixed windows are 90% real-derived in expectation. All runs use seed 42, 512 context, 64 future, batch 32, AdamW, 1,000-step warmup, linear decay, LR 0.0003. Run names must match mode for evaluation. Resume only with identical settings and fingerprint. Raw data, caches and checkpoints are excluded; archived data fingerprint records the actual training corpus, and upstream dataset changes may affect regeneration. Main training time was about 77 minutes per model on a 10 GiB GRID A100X-10C.

## Official evaluator (completed; reproduction instructions)
Extract the locally recovered weight archive into the repository root, which creates `runs/{mixed,synthetic,real}/model/`. The archive is separate from this repository ZIP.
```bash
tar -xzf ~/projects/chronos-trained-models.tar.gz -C .
git clone --branch v1.5.3 --depth 1 https://github.com/amazon-science/chronos-forecasting.git official_chronos
mkdir -p results_official
set -o pipefail
for name in mixed synthetic real public; do
  model_id="$PWD/runs/$name/model"
  if [ "$name" = public ]; then model_id=amazon/chronos-t5-mini; fi
  python -u run_official_seeded.py evaluation.yaml "results_official/$name.csv" \
    --chronos-model-id "$model_id" --device cuda --torch-dtype bfloat16 \
    --batch-size 2 --num-samples 100 2>&1 | tee "official_$name.log" || break
done
```
This reproduces the successful full-run protocol (seed 42 once per model); batch 8 failed in the earlier smoke test, batch 2 succeeded. All five datasets were evaluated without subsampling: Exchange 8, Weather 3,010, ERCOT 8, NN5 111, Tourism 366. Original results are preserved under `artifacts/official`. The optional `run_official_restartable.py` is syntax-checked only and resets the seed per dataset, so its draws need not match the completed full-run protocol. Use batch 1 if memory is insufficient. Do not overwrite archived results.

## Evaluation and limitations
Custom evaluation uses the last horizon of each eligible series, random sampling without replacement (up to 100, seed 42), 100 forecast draws, same cases across models. Classical baselines use at most 1,024 points and IID centered residual bootstrap; ARIMA(1,1,1) and additive Holt-Winters are fixed, not AutoARIMA/AutoETS. MASE uses the median forecast and historical seasonal difference scale; WQL pools pinball loss across targets at quantiles .1–.9. Coverage is the mean per-series fraction inside empirical .1–.9 intervals. Geometric mean of ratios to Seasonal Naive weights datasets equally. One training seed, different nonmasked token budgets, fixed mixed validation distribution, possible upstream training/benchmark overlap not independently audited, and only five benchmark datasets. The custom evaluator is not numerically interchangeable with the upstream GluonTS evaluator.

## Demonstration
`python review_results.py` works without dependencies or model weights. For live tokenization, use `python project.py inspect` after installing dependencies. After extracting the recovered weights, use `python demo.py --model runs/mixed/model`; as a fallback, use `python demo.py --model amazon/chronos-t5-mini` (public baseline, requires internet/cache). Clearly label public forecasts as public; archived custom model plots are recorded results, not live inference. A tiny local model can demonstrate the pipeline but is not the trained full model.

## References
- Ansari et al., Chronos: Learning the Language of Time Series, TMLR 2024, https://arxiv.org/abs/2403.07815
- https://github.com/amazon-science/chronos-forecasting (v1.5.3, fcd09fe8b6bf57643bde7847bf42a6719b7ee205)
- https://huggingface.co/datasets/autogluon/chronos_datasets
- https://huggingface.co/amazon/chronos-t5-mini
