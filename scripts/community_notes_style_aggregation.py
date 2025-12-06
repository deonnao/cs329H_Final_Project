import os
import pandas as pd
import numpy as np
from typing import List, Dict, Optional


def _normalize_choice(x):
    """Normalize judge choices to 'A' or 'B' or None."""
    if pd.isna(x):
        return None
    s = str(x).strip().upper()
    if s in {"A", "B"}:
        return s
    return None


def compute_judge_polarity(
    df: pd.DataFrame,
    judge_choice_suffix: str = "_choice",
) -> Dict[str, float]:
    """
    Compute a simple 1D 'polarity' for each judge, inspired by Community Notes.

    For each judge j:
      - Map A -> -1, B -> +1 over all items.
      - Polarity_j = average of these values.
        * Negative: tends to prefer A.
        * Positive: tends to prefer B.

    Then z-score these polarities across judges so they sit on a common axis.

    Returns:
        dict: {judge_prefix -> polarity_z}
    """
    # Identify judge prefixes
    choice_cols = [c for c in df.columns if c.endswith(judge_choice_suffix)]
    judge_prefixes = [c[: -len(judge_choice_suffix)] for c in choice_cols]

    raw_polarities = {}

    for prefix in judge_prefixes:
        col = prefix + judge_choice_suffix
        choices = df[col].dropna().astype(str).str.upper().str.strip()
        mapped = choices.map({"A": -1, "B": 1})
        # if all are NaN, set to 0 (neutral)
        if mapped.notna().sum() == 0:
            raw_polarities[prefix] = 0.0
        else:
            raw_polarities[prefix] = mapped.mean()

    vals = np.array(list(raw_polarities.values()), dtype=float)
    mean = vals.mean()
    std = vals.std()
    if std == 0:
        std = 1.0  # avoid division by zero; everyone identical => all 0

    polarities_z = {j: (v - mean) / std for j, v in raw_polarities.items()}
    return polarities_z


def community_notes_based_aggregation(
    input_csv: str,
    output_csv: Optional[str] = None,
    judge_choice_suffix: str = "_choice",
    judge_conf_suffix: str = "_confidence",
) -> pd.DataFrame:
    """
    Community Notes–style aggregation inspired by X's bridging-based algorithm.

    For each item:
      1) Compute a bridging score for A and B:
           score(L) = diversity_L * num_supporters_L + alpha * total_confidence_L
         where diversity_L = max(position_j) - min(position_j) across supporting judges,
               position_j is the judge's learned polarity (z-scored),
               and alpha is a small weight on confidence.

      2) Pick the label with higher score.
         If tie, fall back to:
            - higher num_supporters
            - if still tied, 'tie'.

    Adds columns:
        cn_based_choice        ('A'/'B'/'tie')
        cn_based_score_A
        cn_based_score_B
        cn_based_num_A
        cn_based_num_B
        cn_based_total_conf_A
        cn_based_total_conf_B

    Also adds judge polarity columns:
        <prefix>_polarity_z

    Returns the augmented DataFrame and saves to output_csv if provided.
    """
    df = pd.read_csv(input_csv)

    # Identify judge prefixes from *_choice columns
    choice_cols = [c for c in df.columns if c.endswith(judge_choice_suffix)]
    if not choice_cols:
        raise ValueError(f"No judge choice columns found ending with '{judge_choice_suffix}'")

    judge_prefixes = [c[: -len(judge_choice_suffix)] for c in choice_cols]

    # Sanity check confidence columns exist
    conf_cols = [p + judge_conf_suffix for p in judge_prefixes]
    missing_conf = [c for c in conf_cols if c not in df.columns]
    if missing_conf:
        raise ValueError(f"Missing confidence columns for judges: {missing_conf}")

    # 1) Learn a simple polarity position for each judge (1D axis)
    polarities_z = compute_judge_polarity(df, judge_choice_suffix=judge_choice_suffix)

    # Attach polarity columns so you can inspect them later
    for prefix in judge_prefixes:
        df[prefix + "_polarity_z"] = polarities_z[prefix]

    cn_choices = []
    score_A_list = []
    score_B_list = []
    num_A_list = []
    num_B_list = []
    conf_A_list = []
    conf_B_list = []

    alpha = 0.1  # small weight on confidence; tune if you want

    for _, row in df.iterrows():
        scores = {}
        num_supporters = {}
        total_conf = {}

        for label in ["A", "B"]:
            positions = []
            conf_sum = 0.0
            count = 0

            for prefix in judge_prefixes:
                choice = _normalize_choice(row[prefix + judge_choice_suffix])
                if choice == label:
                    count += 1
                    positions.append(polarities_z[prefix])
                    # confidence
                    conf_val = row[prefix + judge_conf_suffix]
                    try:
                        conf_val = float(conf_val)
                    except (TypeError, ValueError):
                        conf_val = 0.0
                    conf_sum += max(conf_val, 0.0)

            num_supporters[label] = count
            total_conf[label] = conf_sum

            if count == 0:
                # No one voted for this label
                scores[label] = -np.inf
            else:
                diversity = max(positions) - min(positions) if len(positions) > 1 else 0.0
                # Bridging-style score: diverse + numerous + slightly confidence-weighted
                scores[label] = diversity * count + alpha * conf_sum

        # Store per-label stats
        score_A_list.append(scores["A"])
        score_B_list.append(scores["B"])
        num_A_list.append(num_supporters["A"])
        num_B_list.append(num_supporters["B"])
        conf_A_list.append(total_conf["A"])
        conf_B_list.append(total_conf["B"])

        # Decide winner
        if scores["A"] > scores["B"]:
            cn_choices.append("A")
        elif scores["B"] > scores["A"]:
            cn_choices.append("B")
        else:
            # tie in bridging score then fall back to raw majority vote
            if num_supporters["A"] > num_supporters["B"]:
                cn_choices.append("A")
            elif num_supporters["B"] > num_supporters["A"]:
                cn_choices.append("B")
            else:
                cn_choices.append("tie")

    df["cn_based_choice"] = cn_choices
    df["cn_based_score_A"] = score_A_list
    df["cn_based_score_B"] = score_B_list
    df["cn_based_num_A"] = num_A_list
    df["cn_based_num_B"] = num_B_list
    df["cn_based_total_conf_A"] = conf_A_list
    df["cn_based_total_conf_B"] = conf_B_list

    if output_csv is not None:
        df.to_csv(output_csv, index=False)
        print(f"[community_notes_based_aggregation] Saved to {os.path.abspath(output_csv)}")

    return df


if __name__ == "__main__":
    input_path = os.path.join("llmaaj_results", "age_ab_pairs_judged.csv")
    output_path = os.path.join("llmaaj_results", "community_notes_based", "age_ab_pairs_judged_community_notes_based.csv")

    community_notes_based_aggregation(input_path, output_path)
