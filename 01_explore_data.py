"""
01_explore_data.py
Team: GoldenGateGfp (GGG) - Nepal
SynBio Challenges 2026 - Protein Design Track

Loads GFP_data.xlsx and prints key statistics about the brightness
dataset and the top historical sequences.
"""

import pandas as pd

DATA_FILE = "GFP_data.xlsx"


def main():
    print("=== Loading data ===")
    brightness_df = pd.read_excel(DATA_FILE, sheet_name="brightness")
    topseqs_df = pd.read_excel(DATA_FILE, sheet_name="beforetopseqs")

    print(f"Brightness records: {len(brightness_df)}")
    print(f"Columns: {list(brightness_df.columns)}")
    print(f"Top sequences: {len(topseqs_df)}")
    print(f"Columns: {list(topseqs_df.columns)}")

    print("\n=== Brightness statistics ===")
    print(f"Min:  {brightness_df['Brightness'].min():.3f}")
    print(f"Max:  {brightness_df['Brightness'].max():.3f}")
    print(f"Mean: {brightness_df['Brightness'].mean():.3f}")

    print("\n=== Top 20 highest-brightness mutations ===")
    print(brightness_df.nlargest(20, "Brightness")[["aaMutations", "Brightness"]])

    print("\n=== Top sequence lengths ===")
    topseqs_df["seq_length"] = topseqs_df["sequence"].str.len()
    print(topseqs_df["seq_length"].describe())

    print("\n=== Chromophore check (residues 65-67, expect S-Y-G) ===")
    ref_seq = topseqs_df.iloc[0]["sequence"]
    print(f"Reference sequence chromophore: {ref_seq[64:67]}")


if __name__ == "__main__":
    main()
