# Entropy LLM Analysis

Analyzing and comparing entropy predictions across Large Language Models (LLMs) and human data (English and German)

## Project Structure

```
├── entropy_llms_utils.py       # Utilities for LLM entropy calculation
├── entropy_gpt4o.ipynb         # GPT-4o entropy analysis notebook
├── entropy_hf.ipynb            # Hugging Face models entropy analysis
├── model_comparison.ipynb      # Cross-model comparison
├── comparison_data/            # Entropy data from all models
│   ├── gpt4o_*_entropy.csv     # GPT-4o predictions
│   ├── gpt2_*_entropy.csv      # GPT-2 predictions
│   ├── llama_*_entropy.csv     # LLaMA predictions
│   ├── roberta_*_entropy.csv   # RoBERTa predictions
│   └── model_comparison_metrics.csv
└── README.md
```

## Requirements

- Python 3.8+
- Jupyter Notebook

### Dependencies

```bash
pip install pandas numpy matplotlib seaborn scipy openai transformers torch
```

## Setup

### OpenAI API Key (for GPT-4o analysis)

Set your OpenAI API key as an environment variable:

You can obtain an API key from [platform.openai.com](https://platform.openai.com).

## Models Analyzed

| Model | Type | Languages |
|-------|------|-----------|
| GPT-4o | OpenAI API | English, German |
| GPT-2 | Hugging Face | English, German |
| LLaMA | Hugging Face | English, German |
| RoBERTa | Hugging Face | English, German |

## Data

The `comparison_data/` folder contains pre-computed entropy values for all models across both languages. 
