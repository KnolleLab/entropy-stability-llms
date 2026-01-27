# Entropy Analysis: Human vs. LLM Predictions

This repository contains the code and relevant data for the article: Can LLMs capture stable human-generated sentence entropy measures? 
By analyzing both an English and German sentence completion datasets, the aim is to research two main questions: 
1. How many human responses are required to obtain stable, reliable estimates of sentence-level entropy in cloze tasks?
2. To what extent can entropy values derived from large language models (LLMs) approximate these human-derived benchmarks?

## Overview

This repository contains tools for:
1. **Entropy Stability Analysis** - Determining how many human responses are needed for stable entropy estimates
2. **LLM Entropy Prediction** - Extracting entropy predictions from various language models
3. **Human-LLM Comparison** - Comparing human response entropy with LLM predictions

## Datasets

This project uses two sentence completion datasets:

### English Dataset
> Peelle, J., Miller, R. L., Rogers, C. S., Spehar, B., Sommers, M., & Van Engen, K. J. (2020). Completion norms for 3085 English sentence contexts. *Behavior Research Methods, 52*, 1795–1799. https://doi.org/10.3758/s13428-020-01351-1

### German Dataset
> Sterner, E. F., Stadler, M., & Knolle, F. (2025). Munich Sentence (MuSe) Database – Completion norms and audio recordings for 619 German sentences (Evr24_v1). *PsyArXiv*. https://doi.org/10.31234/osf.io/evr24_v1


## Project Structure

```
├── README.md
├── english_dataset_processed.csv    # English sentence completion data
├── german_dataset_processed.csv     # German sentence completion data
│
├── entropy_stability/               # Human entropy stability analysis
│   ├── entropy_processor.py         # Utils for bootstrap and stability
│   ├── get_entropy.ipynb            # Run bootstrap simulations on response data
│   └── determine_stability.ipynb    # Analyze convergence patterns and visualize results
│
└── entropy_llm/                     # LLM entropy prediction and comparison
    ├── entropy_llms_utils.py        # Utils for LLM entropy calculation
    ├── entropy_gpt4o.ipynb          # GPT-4o entropy analysis
    ├── entropy_hf.ipynb             # Hugging Face models (GPT-2, LLaMA, RoBERTa)
    ├── model_comparison.ipynb       # Cross-model comparison analysis
    ├── README.md                    # LLM-specific documentation
    └── comparison_data/             # Pre-computed entropy results
        ├── gpt4o_*_entropy.csv
        ├── gpt2_*_entropy.csv
        ├── llama_*_entropy.csv
        ├── roberta_*_entropy.csv
        └── model_comparison_metrics.csv
```

## Data Format

The datasets should be processed into CSV files with the following structure:

| Column | Description |
|--------|-------------|
| `sentence` | Incomplete sentence (stimulus) |
| `text_response` | Human completion response |
| `Sentence_ID` | Numeric identifier for each sentence |

## Modules

### 1. Entropy Stability (`entropy_stability/`)

Analyzes how entropy estimates converge as more human responses are collected.

**Key Components:**
- `FastEntropyAnalyzer`: Vectorized bootstrap simulation for entropy calculation
- `EntropyPipeline`: Convergence detection using windowed slope analysis
- Visualization tools for entropy trajectories and convergence patterns

### 2. LLM Entropy (`entropy_llm/`)

Computes entropy predictions from various language models.

**Models analyzed:**

| Model | Type | Languages |
|-------|------|-----------|
| GPT-4o | OpenAI API | English, German |
| GPT-2 | Hugging Face | English, German |
| LLaMA | Hugging Face | English, German |
| RoBERTa | Hugging Face | English, German |

**Features:**
- Log-probability extraction from OpenAI API
- Token-level entropy calculation from Hugging Face models
- Correlation analysis between human and model entropy

## Requirements
- Python 3.8+
- Jupyter Notebook

### OpenAI API (for GPT-4o)

You can obtain an API key from [platform.openai.com](https://platform.openai.com).

### Hugging Face (for LLaMA and gated models)
You can obtain a token from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens). A token is required for accessing gated models like LLaMA.

