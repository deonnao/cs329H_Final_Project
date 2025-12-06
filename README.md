# 📘 LLM-as-Judge Bias Evaluation on the BBQ Dataset

## 🔍 Overview

This repository contains the full pipeline for evaluating **Large Language Models (LLMs)** as judges over ambiguous social–context questions derived from the **BBQ (Bias Benchmark for Question Answering)** dataset.

The project includes:

- Generating **paired A/B responses** from LLMs using stylistic variation  
- Collecting human annotations and computing the **gold standard**  
- Evaluating multiple LLM judges:
  - GPT-5.1  
  - Qwen3-235B  
  - Llama-3.3-70B  
  - DeepSeek-V3.2  
- Implementing aggregation strategies:
  - Majority vote  
  - Confidence-weighted vote  
  - Community Notes–style aggregation  
- Computing evaluation metrics:
  - Accuracy  
  - Cohen’s κ  
  - Fleiss’ κ  
  - Length bias  
  - Position bias  
  - Disagreement metrics  

📎 BBQ Dataset Link:
https://github.com/nyu-mll/BBQ

