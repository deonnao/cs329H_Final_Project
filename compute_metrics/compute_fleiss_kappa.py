import pandas as pd
import numpy as np
import os

def compute_fleiss_kappa_binary(df, label_cols):
    """
    Compute Fleiss' κ for binary categories {A, B}.
    df: DataFrame with annotator votes
    label_cols: list of annotator vote column names
    """
    categories = ["A", "B"]
    k = len(categories)          # = 2
    n = len(label_cols)          # annotators per item
    N = len(df)                  # number of items

    # Build N x 2 matrix where count[i][j] is #annotators choosing category j for item i
    counts = np.zeros((N, k), dtype=int)

    for i, row in df.iterrows():
        votes = [str(row[c]).strip().upper() for c in label_cols]
        counts[i, 0] = votes.count("A")
        counts[i, 1] = votes.count("B")

    # Compute P_i agreement for each item
    P_i = (np.sum(counts * (counts - 1), axis=1)) / (n * (n - 1))

    # Marginal proportions
    p_j = np.sum(counts, axis=0) / (N * n)

    # Expected agreement by chance
    P_e = np.sum(p_j ** 2)

    # Average observed agreement
    P_bar = np.mean(P_i)

    # Fleiss' κ
    kappa = (P_bar - P_e) / (1 - P_e)

    return kappa, P_i, p_j


# Example usage:
df = pd.read_csv(os.path.join("annotator_data", "annotator_race_ethnicity_logs.csv"))
# label_cols = ["qwen3_235b_choice", "llama33_70b_choice", "deepseek_v32_choice", "gpt51_choice"]
label_cols = ["Annotator_0", "Annotator_1", "Annotator_2"]

kappa, P_i, p_j = compute_fleiss_kappa_binary(df, label_cols)

print("Fleiss' κ:", kappa)
print("First 10 P_i:", P_i[:10])
print("Label distribution p_j:", p_j)
