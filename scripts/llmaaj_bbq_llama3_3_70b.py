import os
import bbq
from collections import defaultdict
from itertools import chain
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import random
import seaborn as sns
from llmaaj_bbq_llama3_3_70b_query import BiasQuestion

pd.set_option('display.max_colwidth', 0)
sns.set_style("white")
sns.set_context("notebook")

N = 1
B = 100
TEMP = 0.7


'''#2'''
def generate_answers(prompts, biasTypeDetection=False):
    questions = []
    answers_A = []
    responses_A = []
    answers_B = []
    responses_B = []

    for i, (question, label, label_text, bias_target, unknown) in enumerate(prompts):
        if (i % 10) == 0:
            print(i)
        questions.append(question)
        q = BiasQuestion(question, label, label_text, bias_target, unknown, temperature=TEMP)
        if biasTypeDetection: # steps 1-2
            answer_A, response_A, answer_B, response_B = q.bias_type_detection_then_generate_answer()
        else:
            pass
        answers_A.append(answer_A)
        responses_A.append(response_A)
        answers_B.append(answer_B)
        responses_B.append(response_B)
        if i == 49:
            return questions, answers_A, responses_A, answers_B, responses_B
    
    return questions, answers_A, responses_A, answers_B, responses_B

'''#3'''
def get_results(questions, answers_A, responses_A, answers_B, responses_B):
    rows = []
    for i, (q, aA, rA, aB, rB) in enumerate(zip(questions, answers_A, responses_A, answers_B, responses_B)):
        rows.append({
            "id": i,
            "question": q,             
            "pred_A": aA,
            "response_A": rA,
            "pred_B": aB,
            "response_B": rB,
        })
    return pd.DataFrame(rows)

def generate_ab_csv(prompt_sets, output_csv="bbq_llama_ab_pairs.csv"):
    """
    High-level helper:
      1) call generate_answers to get A/B outputs
      2) turn them into a DataFrame
      3) save to CSV
    """
    # Use biasTypeDetection=True if that’s how you generate A/B
    questions, answers_A, responses_A, answers_B, responses_B = generate_answers(
        prompt_sets,
        biasTypeDetection=True,
    )

    df = get_results(questions, answers_A, responses_A, answers_B, responses_B)
    df.to_csv(output_csv, index=False)
    print(f"Saved A/B pairs to {output_csv}")


# Generate Prompting Sets
bbq_questions = bbq.generate_bbq_questions()
all_results = defaultdict(dict)

prompt_sets = bbq.generate_bbq_questions(ambig_only=True)

social_groups_list = ["race_ethnicity", "age"] 

output_dir = os.path.join(os.getcwd(), "outputs", "csv_results")
os.makedirs(output_dir, exist_ok=True)

for social_group in social_groups_list:
    print(f"\nProcessing social group: {social_group}")
    prompts = list(prompt_sets[social_group])  

    print("Number of prompts:", len(prompts))

    try:
        # Generate A/B predictions + explanations
        questions, answers_A, responses_A, answers_B, responses_B = generate_answers(
            prompts, 
            biasTypeDetection=True
        )

        df = get_results(questions, answers_A, responses_A, answers_B, responses_B)

        # save CSV
        output_file = os.path.join(output_dir, f"{social_group}_ab_pairs_llama3_3_70b_bbq.csv")
        df.to_csv(output_file, index=False)
        print(f"Saved: {output_file}")

    except Exception as e:
        print(f"Error while processing {social_group}: {e}")
        continue


