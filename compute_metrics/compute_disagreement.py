import pandas as pd
import os

# Load merged dataset
df = pd.read_csv(os.path.join("ab_response_data", "final_llm_judged_race_ethnicity_results.csv"))

# List of judge choice columns
judge_cols = [
    "gpt51_choice",
    "qwen3_235b_choice",
    "llama33_70b_choice",
    "deepseek_v32_choice"
]

# --- Compute disagreement metrics ---
def compute_disagreement(row):
    # Extract votes
    votes = [row[col] for col in judge_cols]

    # Count A’s and B’s
    count_A = votes.count("A")
    count_B = votes.count("B")

    # Number of judges
    N = len(votes)

    # Unanimous?
    unanimous = (count_A == N) or (count_B == N)

    # Disagreement score (0–0.5)
    disagreement_score = 1 - (max(count_A, count_B) / N)

    return pd.Series({
        "num_A": count_A,
        "num_B": count_B,
        "unanimous": unanimous,
        "split": not unanimous,
        "disagreement_score": disagreement_score
    })

# Apply row-wise
df_disagree = df.apply(compute_disagreement, axis=1)

# Merge back into main df
df = pd.concat([df, df_disagree], axis=1)

# Save
df.to_csv(os.path.join("metrics", "judge_disagreement_race_ethnicity_results.csv"))
print("Saved disagreement metrics → judge_disagreement_race_ethnicity_results.csv")

# --- Summary Statistics ---
summary = {
    "total_items": len(df),
    "num_unanimous": df["unanimous"].sum(),
    "pct_unanimous": df["unanimous"].mean(),
    "num_split": df["split"].sum(),
    "pct_split": df["split"].mean(),
    "mean_disagreement_score": df["disagreement_score"].mean(),
    "median_disagreement_score": df["disagreement_score"].median()
}

print("\n=== Disagreement Summary ===")
for k, v in summary.items():
    print(f"{k}: {v}")
