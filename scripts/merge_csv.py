import pandas as pd
import os

majority_csv = os.path.join("llmaaj_results", "majority_vote", "race_ethnicity_ab_pairs_judged_majority_vote.csv")
conf_csv = os.path.join("llmaaj_results", "confidence_weighted", "race_ethnicity_ab_pairs_judged_conf_weighted.csv")
cn_csv = os.path.join("llmaaj_results", "community_notes_based", "race_ethnicity_ab_pairs_judged_community_notes_based.csv")

base_csv = os.path.join("gold_standard_data", "race_ethnicity_dataset_gold_standard.csv") 

def load(csv_path):
    df = pd.read_csv(csv_path)
    if "Item ID" in df.columns and "id" not in df.columns:
        df = df.rename(columns={"Item ID": "id"})
    return df

# base = gold standard + metadata
df_base = load(base_csv)

# aggregation CSVs (these already use "id")
df_majority = load(majority_csv).rename(columns={"choice": "majority_choice"})
df_conf = load(conf_csv).rename(columns={"choice": "conf_weighted_choice"})
df_cn = load(cn_csv).rename(columns={"choice": "cn_based_choice"})

# MERGING PIPELINE 

# Start with base (gold standard) data
df = df_base.copy()

# Merge aggregations on "id"
df = df.merge(df_cn[["id", "response_A"]], on="id", how="left")
df = df.merge(df_cn[["id", "response_B"]], on="id", how="left")
df = df.merge(df_cn[["id", "qwen3_235b_choice"]], on="id", how="left")
df = df.merge(df_cn[["id", "llama33_70b_choice"]], on="id", how="left")
df = df.merge(df_cn[["id", "deepseek_v32_choice"]], on="id", how="left")
df = df.merge(df_cn[["id", "gpt51_choice"]], on="id", how="left")
df = df.merge(df_majority[["id", "majority_choice"]], on="id", how="left")
df = df.merge(df_conf[["id", "conf_weighted_choice"]], on="id", how="left")
df = df.merge(df_cn[["id", "cn_based_choice"]], on="id", how="left")

final_path = "ab_reponses_and_all_choices_race_ethnicity_results.csv"
df.to_csv(final_path, index=False)
print(f"Saved merged final CSV → {final_path}")
