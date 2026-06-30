"""
04_generate_sequences.py
Team: GoldenGateGfp (GGG) - Nepal
SynBio Challenges 2026 - Protein Design Track

Runs a genetic algorithm seeded from the top historical sequences to
generate candidate GFP variants optimized for a combined brightness +
stability fitness score.
"""

import pickle
import random

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, EsmModel

DATA_FILE = "GFP_data.xlsx"
ESM_MODEL_NAME = "facebook/esm2_t33_650M_UR50D"

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
CONSERVED_REGIONS = [(0, 1), (64, 67)]  # start Met, chromophore SYG

POP_SIZE = 200
N_GENERATIONS = 50
MUTATION_RATE = 0.03
CROSSOVER_RATE = 0.7
ELITE_FRACTION = 0.1

BRIGHTNESS_WEIGHT = 0.6
STABILITY_WEIGHT = 0.4


def load_esm():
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


def mutate_sequence(sequence, mutation_rate=MUTATION_RATE, conserved=CONSERVED_REGIONS):
    seq_list = list(sequence)
    n_mut = max(1, int(len(sequence) * mutation_rate))
    mutable = set(range(len(sequence)))
    for start, end in conserved:
        mutable -= set(range(start, end))
    mutable = list(mutable)

    for _ in range(n_mut):
        if not mutable:
            break
        pos = random.choice(mutable)
        current = seq_list[pos]
        new_aa = random.choice([aa for aa in AA_LIST if aa != current])
        seq_list[pos] = new_aa
    return "".join(seq_list)


def recombine(seq1, seq2, n_points=2):
    min_len = min(len(seq1), len(seq2))
    points = sorted(random.sample(range(1, min_len), min(n_points, min_len - 1)))
    child = []
    current, prev = seq1, 0
    for point in points + [min_len]:
        child.append(current[prev:point])
        current = seq2 if current is seq1 else seq1
        prev = point
    return "".join(child)


def fitness(sequence, rf_model, xgb_model, tokenizer, esm_model):
    emb = get_embedding(sequence, tokenizer, esm_model).reshape(1, -1)
    brightness = 0.5 * rf_model.predict(emb)[0] + 0.5 * xgb_model.predict(emb)[0]
    stability = calculate_stability_score(sequence) * 1.5  # scale to brightness range
    combined = BRIGHTNESS_WEIGHT * brightness + STABILITY_WEIGHT * stability
    return combined, brightness, stability


def main():
    print("Loading ESM-2 and trained models...")
    tokenizer, esm_model = load_esm()
    with open("rf_brightness_model.pkl", "rb") as f:
        rf = pickle.load(f)
    with open("xgb_brightness_model.pkl", "rb") as f:
        xgb = pickle.load(f)

    print("Loading seed sequences...")
    topseqs_df = pd.read_excel(DATA_FILE, sheet_name="beforetopseqs")
    seeds = topseqs_df["sequence"].tolist()

    print("Initializing population...")
    population = list(seeds)
    while len(population) < POP_SIZE:
        parent = random.choice(seeds)
        population.append(mutate_sequence(parent))

    elite_size = int(POP_SIZE * ELITE_FRACTION)
    all_candidates = []

    for gen in range(N_GENERATIONS):
        scored = [(seq, *fitness(seq, rf, xgb, tokenizer, esm_model)) for seq in population]
        scored.sort(key=lambda x: x[1], reverse=True)
        all_candidates.extend(scored)

        best = scored[0]
        mean_fit = np.mean([s[1] for s in scored])
        print(f"Generation {gen+1}/{N_GENERATIONS}: "
              f"Best fitness={best[1]:.2f} Brightness={best[2]:.3f} "
              f"Stability={best[3]:.3f} Mean={mean_fit:.2f}")

        elite = [s[0] for s in scored[:elite_size]]
        new_population = list(elite)

        while len(new_population) < POP_SIZE:
            p1, p2 = random.choice(population), random.choice(population)
            child = recombine(p1, p2) if random.random() < CROSSOVER_RATE else p1
            child = mutate_sequence(child)
            new_population.append(child)

        population = new_population

    print("\nSaving all generated candidates to candidates_raw.csv ...")
    df = pd.DataFrame(
        [(seq, fit, br, st) for seq, fit, br, st in all_candidates],
        columns=["Sequence", "Fitness", "Brightness_Score", "Stability_Score"],
    )
    df = df.drop_duplicates(subset="Sequence").sort_values("Fitness", ascending=False)
    df.to_csv("candidates_raw.csv", index=False)
    print(f"Saved {len(df)} unique candidates.")


if __name__ == "__main__":
    main()
