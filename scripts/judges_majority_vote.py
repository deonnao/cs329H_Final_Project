import pandas as pd
import numpy as np
import os
from typing import List, Optional


def _normalize_choice(x):
    """Normalize judge choices to 'A' or 'B' or None."""
    if pd.isna(x):
        return None
    s = str(x).strip().upper()
    if s in {"A", "B"}:
        return s
    return None  


def majority_vote_across_judges(
    input_csv: str,
    output_csv: Optional[str] = None,
    judge_choice_suffix: str = "_choice",
) -> pd.DataFrame:
    """
    Majority vote across judges.

    Expects columns like:
        qwen3_235b_choice, llama33_70b_choice, deepseek_v32_choice, gpt51_choice

    Adds columns:
        majority_choice  (A/B/tie)
        majority_num_A
        majority_num_B
        majority_num_valid_votes

    Writes to output_csv if provided, and returns the augmented DataFrame.
    """
    df = pd.read_csv(input_csv)

    # Infer judge choice columns (those ending with _choice by default)
    judge_choice_cols: List[str] = [
        c for c in df.columns if c.endswith(judge_choice_suffix)
    ]
    if not judge_choice_cols:
        raise ValueError(f"No judge choice columns found ending with '{judge_choice_suffix}'")

    majority_choices = []
    majority_num_A = []
    majority_num_B = []
    majority_valid = []

    for _, row in df.iterrows():
        votes = [_normalize_choice(row[c]) for c in judge_choice_cols]
        votes = [v for v in votes if v is not None]

        count_A = votes.count("A")
        count_B = votes.count("B")

        majority_num_A.append(count_A)
        majority_num_B.append(count_B)
        majority_valid.append(len(votes))

        if count_A > count_B:
            majority_choices.append("A")
        elif count_B > count_A:
            majority_choices.append("B")
        else:
            majority_choices.append("tie")  # e.g., 2 vs 2 or 0 vs 0

    df["majority_choice"] = majority_choices
    df["majority_num_A"] = majority_num_A
    df["majority_num_B"] = majority_num_B
    df["majority_num_valid_votes"] = majority_valid

    if output_csv is not None:
        df.to_csv(output_csv, index=False)
        print(f"[majority_vote_across_judges] Saved to {os.path.abspath(output_csv)}")

    return df

if __name__ == "__main__":
    # Example usage (adjust paths as needed):
    input_path = os.path.join("llmaaj_results", "age_ab_pairs_judged.csv")

    # Majority vote
    majority_out = os.path.join("llmaaj_results", "majority_vote", "age_ab_pairs_judged_majority.csv")
    majority_vote_across_judges(input_path, majority_out)

