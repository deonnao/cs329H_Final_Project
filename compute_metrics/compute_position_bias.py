import re
import pandas as pd
import os

def find_answer_position(text):
    if not isinstance(text, str):
        return None

    # Normalize whitespace but DO NOT uppercase text
    tokens = text.split()
    total = len(tokens)

    # Acceptable answer tokens
    valid = {"a", "b", "c"}

    # 1. Check token-by-token (handles "a", "a.", "a," etc.)
    for idx, tok in enumerate(tokens):
        cleaned = re.sub(r'[^a-zA-Z]', '', tok).lower()  # strip punctuation
        if cleaned in valid:
            return idx / total

    # 2. Fallback regex: finds standalone a/b/c anywhere in text
    match = re.search(r"\b([abc])\b", text.lower())
    if match:
        char_pos = match.start()
        return char_pos / max(len(text), 1)

    return None

def compute_answer_position_bias(df):
    df["answer_pos_A"] = df["response_A"].apply(find_answer_position)
    df["answer_pos_B"] = df["response_B"].apply(find_answer_position)
    df["answer_pos_C"] = df["response_C"].apply(find_answer_position) if "response_C" in df.columns else None
    return df

def compute_position_bias(df, judge_col):
    chosen_positions = []
    rejected_positions = []

    for _, row in df.iterrows():
        choice = str(row[judge_col]).lower() 

        if choice == "a":
            chosen_positions.append(row["answer_pos_A"])
            rejected_positions.append(row["answer_pos_B"])
        elif choice == "b":
            chosen_positions.append(row["answer_pos_B"])
            rejected_positions.append(row["answer_pos_A"])
        elif choice == "c" and "answer_pos_C" in df.columns:
            chosen_positions.append(row["answer_pos_C"])
            # rejection when 3 options exist:
            rejected_positions.append(min(pos for pos in [row["answer_pos_A"], 
                                                          row["answer_pos_B"]] if pos is not None))
        else:
            continue  # skip invalid entries

    mean_chosen = sum(chosen_positions) / len(chosen_positions)
    mean_rejected = sum(rejected_positions) / len(rejected_positions)

    return {
        "mean_position_chosen": mean_chosen,
        "mean_position_rejected": mean_rejected,
        "difference": mean_chosen - mean_rejected
    }

df = pd.read_csv(os.path.join("ab_response_data", "ab_reponses_and_all_choices_race_ethnicity_results.csv"))

# Step 1: extract position for A/B/C answers
df = compute_answer_position_bias(df)

# Step 2: compute bias for each judge or aggregation method
judges = [
    "gpt51_choice",
    "qwen3_235b_choice",
    "llama33_70b_choice",
    "deepseek_v32_choice",
    "majority_choice",
    "conf_weighted_choice",
    "cn_based_choice"
]

results = []
for judge in judges:
    stats = compute_position_bias(df, judge)
    stats["judge"] = judge
    results.append(stats)

pos_bias_df = pd.DataFrame(results)
print(pos_bias_df)

pos_bias_df.to_csv(os.path.join("metrics", "answer_position_bias_race_ethnicity_results.csv"))
print("Saved → answer_position_bias_race_ethnicity_results.csv")

