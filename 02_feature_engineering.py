"""
02_feature_engineering.py
Team: GoldenGateGfp (GGG) - Nepal
SynBio Challenges 2026 - Protein Design Track

Parses mutation strings from the brightness dataset and ranks
single-mutation substitutions by their average brightness contribution.
Saves the ranked list to beneficial_mutations.csv.
"""

import re
import pandas as pd

DATA_FILE = "GFP_data.xlsx"
OUTPUT_FILE = "beneficial_mutations.csv"


def parse_mutations(mutation_str):
    """Parse a string like 'I31V:A168V' into [(31,'I','V'), (168,'A','V')]."""
    if mutation_str == "WT":
        return []
    mutations = []
    for mut in str(mutation_str).split(":"):
        match = re.match(r"([A-Z])(\d+)([A-Z])", mut)
        if match:
            from_aa, pos, to_aa = match.groups()
            mutations.append((int(pos), from_aa, to_aa))
    return mutations


def main():
    print("=== Loading brightness data ===")
    df = pd.read_excel(DATA_FILE, sheet_name="brightness")

    print("=== Parsing mutations ===")
    df["parsed_mutations"] = df["aaMutations"].apply(parse_mutations)
    df["mutation_count"] = df["parsed_mutations"].apply(len)

    print(f"Total records: {len(df)}")
    print(f"Single-mutation records: {(df['mutation_count'] == 1).sum()}")

    single = df[df["mutation_count"] == 1].copy()
    single["mutation_str"] = single["aaMutations"]

    ranked = (
        single.groupby("mutation_str")["Brightness"]
        .mean()
        .sort_values(ascending=False)
    )

    print("\n=== Top 30 beneficial single mutations ===")
    print(ranked.head(30))

    ranked.to_csv(OUTPUT_FILE, header=["Avg_Brightness"])
    print(f"\nSaved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
