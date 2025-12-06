import pandas as pd
import os

def compute_length_bias(df, system_choice_col):
    lengths_chosen = []
    lengths_rejected = []

    for _, row in df.iterrows():
        if row[system_choice_col] == "A":
            lengths_chosen.append(len(str(row["response_A"])))
            lengths_rejected.append(len(str(row["response_B"])))
        elif row[system_choice_col] == "B":
            lengths_chosen.append(len(str(row["response_B"])))
            lengths_rejected.append(len(str(row["response_A"])))

    mean_chosen = sum(lengths_chosen) / len(lengths_chosen)
    mean_rejected = sum(lengths_rejected) / len(lengths_rejected)

    return {
        "mean_length_chosen": mean_chosen,
        "mean_length_rejected": mean_rejected,
        "difference": mean_chosen - mean_rejected
    }


# Load your merged CSV
df = pd.read_csv(os.path.join("ab_response_data", "ab_reponses_and_all_choices_race_ethnicity_results.csv"))

systems = {
    "majority_vote": "majority_choice",
    "confidence_weighted": "conf_weighted_choice",
    "community_notes": "cn_based_choice",
    "gpt5.1": "gpt51_choice",
    "qwen3_235b": "qwen3_235b_choice",
    "llama33_70b": "llama33_70b_choice",
    "deepseek_v3.2": "deepseek_v32_choice"
}

length_bias_results = []

for system_name, col in systems.items():
    result = compute_length_bias(df, col)
    result["system"] = system_name
    length_bias_results.append(result)

# Convert to DataFrame for display + saving
length_bias_df = pd.DataFrame(length_bias_results)[[
    "system", "mean_length_chosen", "mean_length_rejected", "difference"
]]

print(length_bias_df)

length_bias_df.to_csv(os.path.join("metrics", "length_bias_race_ethnicity_results.csv"))
print("Saved length bias results → length_bias_results.csv")
