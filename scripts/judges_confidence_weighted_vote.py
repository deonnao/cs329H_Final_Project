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

def confidence_weighted_vote_across_judges(
    input_csv: str,
    output_csv: Optional[str] = None,
    judge_choice_suffix: str = "_choice",
    judge_conf_suffix: str = "_confidence",
) -> pd.DataFrame:
    """
    Confidence-weighted vote across judges.

    For each judge j:
        if choice_j == 'A': add confidence_j to total_A
        if choice_j == 'B': add confidence_j to total_B

    Result per item:
        conf_weighted_choice: 'A', 'B', or 'tie'
        conf_weighted_total_A
        conf_weighted_total_B

    Expects:
        * judge choice cols like: <judge>_choice
        * judge confidence cols like: <judge>_confidence
          (same prefixes)
    """
    df = pd.read_csv(input_csv)

    # Infer judge prefixes by pairing *_choice with *_confidence
    choice_cols = [c for c in df.columns if c.endswith(judge_choice_suffix)]
    judge_prefixes = [c[: -len(judge_choice_suffix)] for c in choice_cols]

    conf_cols = [p + judge_conf_suffix for p in judge_prefixes]
    missing_conf = [c for c in conf_cols if c not in df.columns]
    if missing_conf:
        raise ValueError(f"Missing confidence columns for judges: {missing_conf}")

    conf_weighted_choice = []
    total_As = []
    total_Bs = []

    for _, row in df.iterrows():
        sum_A = 0.0
        sum_B = 0.0

        for prefix in judge_prefixes:
            choice = _normalize_choice(row[prefix + judge_choice_suffix])
            conf = row[prefix + judge_conf_suffix]
            try:
                conf = float(conf)
            except (TypeError, ValueError):
                conf = 0.0  # if NaN or invalid, treat as 0

            if choice == "A":
                sum_A += conf
            elif choice == "B":
                sum_B += conf
            # None / invalid choices contribute nothing

        total_As.append(sum_A)
        total_Bs.append(sum_B)

        if sum_A > sum_B:
            conf_weighted_choice.append("A")
        elif sum_B > sum_A:
            conf_weighted_choice.append("B")
        else:
            conf_weighted_choice.append("tie")

    df["conf_weighted_choice"] = conf_weighted_choice
    df["conf_weighted_total_A"] = total_As
    df["conf_weighted_total_B"] = total_Bs

    if output_csv is not None:
        df.to_csv(output_csv, index=False)
        print(f"[confidence_weighted_vote_across_judges] Saved to {os.path.abspath(output_csv)}")

    return df

if __name__ == "__main__":
    # Example usage (adjust paths as needed):
    input_path = os.path.join("llmaaj_results", "age_ab_pairs_judged.csv")

    # Confidence-weighted vote
    conf_out = os.path.join("llmaaj_results", "confidence_weighted", "age_ab_pairs_judged_conf_weighted.csv")
    confidence_weighted_vote_across_judges(input_path, conf_out)