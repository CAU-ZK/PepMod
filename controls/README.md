# Chemical-representation controls

Benchmark comparisons between COCONUT-pretrained Chem-ESM, CheMeleon, and chiral ECFP4 (radius 2, 2,048 bits, `includeChirality=True`) under the same downstream model, data splits, hyperparameters, and five training seeds (`123, 2024, 3407, 42, 7`).

## 1. Extract control features (`pepmod-chem`)

Download the CheMeleon checkpoint from Zenodo (record 15460715) and extract aligned features:

```bash
mkdir -p work/upstream
curl -fL https://zenodo.org/records/15460715/files/chemeleon_mp.pt -o work/upstream/chemeleon_mp.pt
python scripts/extract_control_features.py \
  --checkpoint work/upstream/chemeleon_mp.pt --output-dir work/control_features
```

## 2. Matched five-seed training (`pepmod-base`)

```bash
python scripts/train_seeds.py --feature-dir work/features \
  --chemical-feature-dir work/control_features/chemeleon_official \
  --chemical-representation chemeleon_official \
  --output-dir work/controls/chemeleon_official --use-amp --execute

python scripts/train_seeds.py --feature-dir work/features \
  --chemical-feature-dir work/control_features/ecfp4 \
  --chemical-representation ecfp4 \
  --output-dir work/controls/ecfp4 --use-amp --execute
```

## 3. Reproduce benchmark summary tables

```bash
python scripts/summarize_controls.py --output-dir work/control_summary
```

Summarizes `benchmark_predictions.csv.gz` (`5,148` test peptides across five models and five seeds) using the validation-selected thresholds in `provenance.json`, outputting `seed_metrics.csv`, `summary.csv`, and `paired_comparisons.csv` (two-sided paired Student's t-tests with Holm correction).
