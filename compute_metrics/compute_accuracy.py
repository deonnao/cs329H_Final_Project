import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score


def evaluate_alignment(df, system_cols, gold_col="Gold"):
    """
    df : DataFrame containing predictions and human gold labels
    system_cols: dict mapping method_name -> column_name in df
    gold_col: name of human gold column

    Returns: DataFrame with accuracy and kappa for each method
    """
    results = []

    for method_name, col_name in system_cols.items():

        # Drop rows where the system prediction is missing
        valid = df[[gold_col, col_name]].dropna()

        acc = accuracy_score(valid[gold_col], valid[col_name])
        kappa = cohen_kappa_score(valid[gold_col], valid[col_name])

        results.append({
            "method": method_name,
            "accuracy": acc,
            "cohen_kappa": kappa,
            "num_items_evaluated": len(valid)
        })

    return pd.DataFrame(results)


if __name__ == "__main__":
    # Example: load your final combined results CSV
    df = pd.read_csv("final_llm_judged_race_ethnicity_results.csv")

    system_cols = {
        # --- individual LLM judge models ---
        "gpt5.1": "gpt51_choice",
        "qwen3_235b": "qwen3_235b_choice",
        "llama33_70b": "llama33_70b_choice",
        "deepseek_v3.2": "deepseek_v32_choice",

        # --- aggregation methods ---
        "majority_vote": "majority_choice",
        "confidence_weighted": "conf_weighted_choice",
        "community_notes": "cn_based_choice",
    }

    results_df = evaluate_alignment(df, system_cols)
    print(results_df)

    results_df.to_csv("human_alignment_race_ethnicity_results.csv", index=False)
    print("Saved results → human_alignment_results.csv")
