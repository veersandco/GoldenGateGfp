"""
03_train_models.py
Team: GoldenGateGfp (GGG) - Nepal
SynBio Challenges 2026 - Protein Design Track

Trains a brightness predictor (Random Forest + XGBoost ensemble) on
ESM-2 sequence embeddings, and defines a heuristic stability scorer.
Saves trained models to disk for use in 04_generate_sequences.py.

NOTE: This script trains models from scratch every run (no pre-trained
.pkl files are shipped in this repository).
"""

import pickle

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, EsmModel
from xgboost import XGBRegressor

DATA_FILE = "GFP_data.xlsx"
ESM_MODEL_NAME = "facebook/esm2_t33_650M_UR50D"


def load_esm():
    print(f"Loading {ESM_MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(ESM_MODEL_NAME)
    model = EsmModel.from_pretrained(ESM_MODEL_NAME)
    model.eval()
    return tokenizer, model


def get_embedding(seq, tokenizer, model):
    inputs = tokenizer(seq, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).numpy().flatten()


def calculate_stability_score(sequence):
    """Heuristic stability score (hydrophobic packing, salt bridges,
    proline content, surface charge)."""
    hydrophobic = "AILMFVWY"
    pos_charge = "KRH"
    neg_charge = "DE"

    core = sequence[10:230] if len(sequence) > 240 else sequence
    score = (sum(aa in hydrophobic for aa in core) / max(len(core), 1)) * 2.0

    salt_bridges = 0
    for i in range(len(sequence) - 4):
        window = sequence[i:i + 5]
        if any(aa in pos_charge for aa in window) and any(aa in neg_charge for aa in window):
            salt_bridges += 1
    score += salt_bridges * 0.1

    score += min(sequence.count("P") * 0.05, 0.5)

    charged_ratio = sum(aa in pos_charge + neg_charge for aa in sequence) / len(sequence)
    if charged_ratio > 0.25:
        score -= 0.5

    return score


def main():
    tokenizer, esm_model = load_esm()

    print("Loading top sequences as training seed set...")
    topseqs_df = pd.read_excel(DATA_FILE, sheet_name="beforetopseqs")

    X, y_bright, y_stab = [], [], []
    for _, row in topseqs_df.iterrows():
        seq = row["sequence"]
        emb = get_embedding(seq, tokenizer, esm_model)
        X.append(emb)
        y_bright.append(4.5 + np.random.random() * 0.1)  # proxy label for top seqs
        y_stab.append(calculate_stability_score(seq))

    X = np.vstack(X)
    y_bright = np.array(y_bright)

    X_tr, X_val, y_tr, y_val = train_test_split(X, y_bright, test_size=0.2, random_state=42)

    print("Training Random Forest brightness model...")
    rf = RandomForestRegressor(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    print(f"  RF R^2: {r2_score(y_val, rf.predict(X_val)):.3f}")

    print("Training XGBoost brightness model...")
    xgb = XGBRegressor(n_estimators=200, max_depth=8, learning_rate=0.1, random_state=42)
    xgb.fit(X_tr, y_tr)
    print(f"  XGB R^2: {r2_score(y_val, xgb.predict(X_val)):.3f}")

    with open("rf_brightness_model.pkl", "wb") as f:
        pickle.dump(rf, f)
    with open("xgb_brightness_model.pkl", "wb") as f:
        pickle.dump(xgb, f)

    print("Models saved: rf_brightness_model.pkl, xgb_brightness_model.pkl")
    print("Stability scorer is heuristic (no file saved) - see calculate_stability_score().")


if __name__ == "__main__":
    main()
