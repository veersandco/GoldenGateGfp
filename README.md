# GFP Optimization Pipeline — Team GoldenGateGfp (GGG)

**SynBio Challenges 2026 — Protein Design Track**
**Team:** GoldenGateGfp (GGG) — Nepal

## Overview
This repository contains our computational pipeline for designing GFP
variants with high fluorescence brightness and thermal stability at
72°C. The pipeline combines empirical mutation analysis, ESM-2 protein
language model embeddings, an ensemble brightness predictor
(Random Forest + XGBoost), a heuristic stability scorer, and a genetic
algorithm to generate and select the final 6 submitted sequences.

**Note:** No pre-trained model files are shipped in this repository.
Running `03_train_models.py` trains the brightness models from scratch.

## Environment Configuration

**System requirements:**
- Python 3.10+
- 16GB+ RAM recommended
- GPU optional (significantly speeds up ESM-2 embedding generation)

**Setup:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Model Dependencies

All dependencies are listed in `requirements.txt`. Key components:
- `torch`, `transformers`, `fair-esm` — for ESM-2 (650M) protein embeddings
- `scikit-learn`, `xgboost` — for the brightness prediction ensemble
- `pandas`, `numpy`, `openpyxl` — data handling
- `biopython` — sequence utilities

## Required Input Files (not included — obtain from organizers)
- `GFP_data.xlsx` — brightness records (`brightness` sheet) and top
  historical sequences (`beforetopseqs` sheet)
- `Exclusion_List.csv` — sequences disallowed from submission

Place both files in the repository root before running the scripts.

## Inference Instructions

Run the scripts in order:

```bash
# 1. Explore the dataset
python3 scripts/01_explore_data.py

# 2. Extract beneficial mutations
python3 scripts/02_feature_engineering.py

# 3. Train brightness predictor models (no pre-trained files provided)
python3 scripts/03_train_models.py

# 4. Generate and evolve candidate sequences
python3 scripts/04_generate_sequences.py

# 5. Validate constraints, check exclusion list, select final 6
python3 scripts/05_validate_select.py
```

**Final output:** `Team GoldenGateGfp.csv` — the 6 submitted sequences
in `Team_Name, Seq_ID, Sequence` format.

## Methodology Summary
- **Data:** Historical GFP brightness/mutation records and top
  historical reference sequences
- **Sequence representation:** ESM-2 (650M parameter) embeddings
- **Brightness predictor:** Ensemble of Random Forest + XGBoost
- **Stability predictor:** Heuristic (hydrophobic packing, salt
  bridges, proline placement, surface-charge penalty)
- **Fitness function:** `0.6 × Brightness_Score + 0.4 × Stability_Score`
- **Search strategy:** Genetic algorithm (population 200, 50
  generations, 3% mutation rate, 70% crossover rate, top-10% elitism)
- **Validation:** Length (220–250 aa), starts with M, valid amino
  acids only, no stop codons, exclusion-list check, diversity filter
  (<95% pairwise identity)

## Repository Structure
```
├── README.md
├── requirements.txt
├── Team GoldenGateGfp.csv
├── scripts/
│   ├── 01_explore_data.py
│   ├── 02_feature_engineering.py
│   ├── 03_train_models.py
│   ├── 04_generate_sequences.py
│   └── 05_validate_select.py
```

## Contact
Team GoldenGateGfp (GGG) — Nepal
Nepoliyan Ghimire
Golden Gate
ghimirenepoliyan9@gmail.com
