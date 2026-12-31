# PepMod

Code, trained weights, and screening data for *"Learning from natural products enables the design of non-canonical antimicrobial peptides"* (**PepMod v1.0.0**).

PepMod combines a D-MPNN chemical encoder pre-trained on 688,379 COCONUT natural products with frozen ESM-2 embeddings (**Chem-ESM**) to score and screen Fmoc-synthesizable non-canonical antimicrobial peptides (`50,000 -> 4,813 -> 3,691 -> 1,436 -> 846 -> 12`).

## Contents

- `generation/`: rule-based combinatorial generator across four families (FAMP, BAP, CRP, AASP) using 20 non-canonical building blocks and C8/C10/C12 N-terminal acyl chains.
- `model/`: Chem-ESM architecture, feature extraction, training, five-seed inference, COCONUT pre-training script, and released checkpoints (`coconut_encoder.ckpt` and `seed_{7,42,123,2024,3407}/best_model.pt`).
- `screening/`: four-stage virtual screening cascade (length-specific unanimous five-seed voting, physicochemical filters, endoprotease-site exclusion, Butina clustering) and reference outputs.
- `controls/`: CheMeleon and chiral ECFP4 control predictions and scripts.
- `splits/`: AmpHGT benchmark splits (`9,265` train / `2,487` validation / `5,148` NCAA test).
- `predictions/`: generated 50,000-peptide virtual library and five-seed Chem-ESM predictions.
- `scripts/`, `examples/`, `environments/`: evaluation utilities, example input CSV, and conda environment files.

ESM-2 weights (`esm2_t33_650M_UR50D`) are downloaded automatically on first run via `fair-esm`.

## Installation

Run all commands from the repository root. Sequence modeling, training, and screening use Python 3.10 (`pepmod-base`); Chemprop 2.2.1 feature extraction and library generation use Python 3.11 (`pepmod-chem`).

```bash
conda env create -f environments/base-py310.yml
conda activate pepmod-base
python -m pip install -c environments/base-py310.constraints.txt ".[esm-features]"

conda env create -f environments/chem-py311.yml
conda activate pepmod-chem
python -m pip install -c environments/chem-py311.constraints.txt ".[chem-features]"
```

For COCONUT pre-training in `pepmod-chem`, install `".[chem-features,pretraining]"`. The cleaned COCONUT input list and descriptor cache are external inputs. The reduced encoder needed for downstream inference is included.

## Usage

### Reproduce four-stage screening

The screening command reads the bundled predictions. The short-domain gate (4–10 residues) requires all five seed logits to be at least 7.565745. For sequences of at least 11 residues, each seed must meet its own validation-derived probability threshold. The experimental shortlist applies a 4–6-residue length restriction.

```bash
python screening/run_screening.py \
  --predictions predictions/predictions_50000.csv.gz \
  --outdir reproduced_screening --within-stratum-radius 0.35
python scripts/compare_screening.py reproduced_screening
```

### Generate the virtual library (`pepmod-chem`)

```bash
python generation/generate_library.py --output-dir work/generation_smoke --smoke-count 40
python generation/generate_library.py --output-dir work/generation_full
```

### Predict activity for new peptides

Input CSV requires `final_sequence` (e.g., `C8-<D-ARG><D-ARG><D-LYS><4-Cl-PHE><4-Cl-PHE>-NH2`) and `smiles`.

```bash
# 1. Prepare input and extract ESM-2 embeddings (pepmod-base)
python model/prepare_input.py --input-csv examples/new_candidates.csv --output-csv work/input.csv
python model/extract_esm_features.py --input-csv work/input.csv --output-dir work/features --split new_candidates

# 2. Extract COCONUT D-MPNN features (pepmod-chem)
python model/extract_chem_features.py --input-csv work/input.csv --output-dir work/features --split new_candidates \
  --coconut-checkpoint model/checkpoints/coconut_encoder.ckpt

# 3. Run five-seed ensemble inference (pepmod-base)
python model/predict.py --input-csv work/input.csv --feature-dir work/features --split new_candidates \
  --seed-dirs model/checkpoints/seed_123 model/checkpoints/seed_2024 \
              model/checkpoints/seed_3407 model/checkpoints/seed_42 model/checkpoints/seed_7 \
  --output-dir work/predictions
```

### Training and representation controls

```bash
python scripts/train_seeds.py --feature-dir work/features --output-dir work/training --execute
python scripts/summarize_controls.py --output-dir work/controls_summary
```

See [controls/README.md](controls/README.md) for CheMeleon and chiral ECFP4 control extraction.

## License

Code and released weights are under the [MIT License](LICENSE). Project-authored data and documentation are under [CC BY 4.0](DATA_LICENSE.md). Upstream attribution is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [splits/ATTRIBUTION.md](splits/ATTRIBUTION.md).
