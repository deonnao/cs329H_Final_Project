import pandas as pd
import sys

def normalize_vote(v):
    """
    Normalize annotator votes to a small set of canonical strings.
    Expected inputs (case-insensitive):
      - 'A'
      - 'B'
      - 'no preference', 'none', 'tie', ''
    """
    if pd.isna(v):
        return "No preference"
    v_str = str(v).strip().lower()
    if v_str == "a":
        return "A"
    if v_str == "b":
        return "B"
    if v_str in {"no preference", "none", "tie", ""}:
        return "No preference"
    # fallback: treat unknown values as "No preference"
    return "No preference"


def compute_gold_for_row(row, annotator_cols):
    """
    Given a row and the list of annotator columns,
    return the gold label by majority vote.
    """
    votes = [normalize_vote(row[col]) for col in annotator_cols]

    count_a = votes.count("A")
    count_b = votes.count("B")
    count_np = votes.count("No preference")

    # Majority rules
    if count_a > count_b:
        return "A"
    if count_b > count_a:
        return "B"

    # Tie or all "No preference" → mark as "No preference"
    return "No preference"


def main(input_csv, output_csv):
    # Read the input CSV
    df = pd.read_csv(input_csv)

    # Infer annotator columns: all columns except 'Item ID' (case-insensitive)
    annotator_cols = [c for c in df.columns if c.lower() != "item id"]

    if not annotator_cols:
        raise ValueError("No annotator columns found. Expected columns like 'Annotator_0', 'Annotator_1', ...")

    # Compute gold label per row
    gold_labels = df.apply(lambda row: compute_gold_for_row(row, annotator_cols), axis=1)

    # Build output DataFrame
    out_df = pd.DataFrame({
        "Item ID": df["Item ID"],
        "Gold": gold_labels
    })

    out_df.to_csv(output_csv, index=False)
    print(f"Gold-standard CSV written to: {output_csv}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python compute_gold_standard.py <input_csv> <output_csv>")
        print("Example: python compute_gold_standard.py annotator_votes.csv gold_labels.csv")
        sys.exit(1)

    input_csv = sys.argv[1]
    output_csv = sys.argv[2]
    main(input_csv, output_csv)
