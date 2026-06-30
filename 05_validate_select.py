"""
05_validate_select.py
Team: GoldenGateGfp (GGG) - Nepal
SynBio Challenges 2026 - Protein Design Track

Validates all generated candidates against competition rules, removes
sequences found in the Exclusion_List.csv, and selects a diversified
final set of 6 sequences. Writes the final submission CSV.
"""

import pandas as pd

TEAM_NAME = "GoldenGateGfp"
CANDIDATES_FILE = "candidates_raw.csv"
EXCLUSION_FILE = "Exclusion_List.csv"
OUTPUT_FILE = "Team GoldenGateGfp.csv"

VALID_AAS = set("ACDEFGHIKLMNPQRSTVWY")
MIN_LEN, MAX_LEN = 220, 250
DIVERSITY_THRESHOLD = 0.95  # max allowed pairwise identity


def validate_sequence(seq):
    if not (MIN_LEN <= len(seq) <= MAX_LEN):
        return False, f"Invalid length: {len(seq)}"
    if seq[0] != "M":
        return False, "Does not start with Methionine"
    if any(aa not in VALID_AAS for aa in seq):
        return False, "Contains invalid characters"
    if "*" in seq:
        return False, "Contains stop codon"
    return True, "Valid"


def sequence_identity(seq1, seq2):
    min_len = min(len(seq1), len(seq2))
    matches = sum(1 for a, b in zip(seq1[:min_len], seq2[:min_len]) if a == b)
    return matches / min_len


def select_diverse_top_n(df, n=6, threshold=DIVERSITY_THRESHOLD):
    selected = []
    for _, row in df.iterrows():
        if len(selected) >= n:
            break
        seq = row["Sequence"]
        if all(sequence_identity(seq, s["Sequence"]) <= threshold for s in selected):
            selected.append(row)
    return pd.DataFrame(selected)


def main():
    print("Loading candidates...")
    df = pd.read_csv(CANDIDATES_FILE)
    print(f"Total candidates: {len(df)}")

    print("Applying format validation...")
    mask = df["Sequence"].apply(lambda s: validate_sequence(s)[0])
    df = df[mask]
    print(f"Passing format validation: {len(df)}")

    print("Checking exclusion list...")
    exclusion_df = pd.read_csv(EXCLUSION_FILE)
    excluded = set(exclusion_df.iloc[:, 0].values) if "Sequence" not in exclusion_df.columns \
        else set(exclusion_df["Sequence"].values)
    df = df[~df["Sequence"].isin(excluded)]
    print(f"Novel sequences remaining: {len(df)}")

    print("Selecting diverse top 6 by fitness...")
    df = df.sort_values("Fitness", ascending=False)
    final = select_diverse_top_n(df, n=6)

    if len(final) < 6:
        print(f"WARNING: only {len(final)} diverse sequences found, relaxing threshold.")
        final = select_diverse_top_n(df, n=6, threshold=0.99)

    submission = pd.DataFrame({
        "Team_Name": [TEAM_NAME] * len(final),
        "Seq_ID": range(1, len(final) + 1),
        "Sequence": final["Sequence"].values,
    })

    submission.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved final submission to {OUTPUT_FILE}")
    print(submission)


if __name__ == "__main__":
    main()
