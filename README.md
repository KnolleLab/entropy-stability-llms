# Can LLMs capture stable human-generated sentence entropy measures?

Code and data for the article *Can LLMs capture stable human-generated sentence entropy measures?*
Using English and German sentence-completion (cloze) norms, it addresses two questions:

1. How many human responses are required to obtain stable, reliable estimates of sentence-level entropy in cloze
   tasks?
2. To what extent can entropy values derived from large language models (LLMs) approximate these human-derived
   benchmarks?

The analysis has two parts:

- **Entropy stability** (`entropy_stability/`): how many human responses a sentence needs before its entropy
  estimate stabilises, with a plug-in vs. Miller–Madow (bias-corrected) comparison and a sensitivity analysis of
  the convergence criterion.
- **LLM entropy** (`entropy_llm/`): sentence-level entropy from GPT-4o (OpenAI API) and from Hugging Face models
  (GPT-2, RoBERTa/GottBERT, Llama-2-7B and Llama-2-7B-chat, Qwen2.5-1.5B), compared with human entropy.

## Data

| Language | Dataset | Data source | In this repository |
|---|---|---|---|
| English | Peelle, J. E., Miller, R. L., Rogers, C. S., Spehar, B., Sommers, M. S., & Van Engen, K. J. (2020). Completion norms for 3085 English sentence contexts. *Behavior Research Methods*, 52(4), 1795–1799. https://doi.org/10.3758/s13428-020-01351-1 | https://osf.io/jnhqb | `english_processed.csv` (processed) |
| German | Sterner, E. F., Stadler, M., & Knolle, F. (2026). Munich Sentence (MuSe) Database: Completion norms and audio recordings for 619 German sentences. *Behavior Research Methods*, 58, 114. https://doi.org/10.3758/s13428-026-02993-3 | https://osf.io/ktnze | `german_ready.csv` (sentence and response columns only) |
| French | Brunel, J., Dujardin, E., & Delord, S. (2025). Emotional valence, cloze probability, and entropy: Completion norms for 403 French sentences. *Behavior Research Methods*, 57, 81. https://doi.org/10.3758/s13428-025-02604-7 | https://osf.io/7pc46 | Not included. Download the raw file and save it as `raw_french_brunel.xlsx` |
| Spanish (Mexican) | Angulo-Chavira, A. Q., Castellón-Flores, A. M., Ciria, A., & Arias-Trejo, N. (2024). Sentence-final completion norms for 2925 Mexican Spanish sentence contexts. *Behavior Research Methods*, 56(3), 2486–2498. https://doi.org/10.3758/s13428-023-02160-y | https://osf.io/js359 | Not included. Download the raw file and save it as `raw_spanish.xlsx` |

The English norms by Peelle et al. (2020) are licensed under CC BY 4.0 (https://osf.io/jnhqb);
`english_processed.csv` is a processed version of these data, redistributed under the same licence.

`reshape_datasets.py` converts the French and Spanish raw files into `french_processed.csv` and `spanish_processed.csv`. These two datasets are used only in Supplementary Fig. S4.

```bash
python reshape_datasets.py --french raw_french_brunel.xlsx --spanish raw_spanish.xlsx
```

The processed files have one row per response:

| Column | Description |
|--------|-------------|
| `sentence` | Sentence fragment (stimulus) |
| `text_response` (German: `sp_response`) | Completion given by one participant |

`english_subsample_476.csv` lists the 476 English sentences used in all LLM analyses (the German set is the 476
sentences with at least 100 responses).

## Figures and tables

| Article | File | Made by |
|---------|------|---------|
| Figure 1 | `figures/1_convergence_stability.pdf` | `entropy_stability/determine_stability.ipynb` |
| Figure 2 | `figures/2_model_comparison.png` | `entropy_llm/model_comparison.ipynb` |
| Table 3 | `entropy_llm/open_weight_results/model_comparison_table.{csv,xlsx}` | `entropy_llm/model_comparison.ipynb` |
| Supplementary Table S1 (English closed-class words) | `_ENGLISH_FUNCTION_WORDS` in `entropy_llm/entropy_llms_utils.py` (German token filter) | — |
| Supplementary Fig. S1 (convergence sensitivity) | `figures/s1_convergence_sensitivity.pdf` | `entropy_stability/determine_stability.ipynb` |
| Supplementary Fig. S2 (temperature × top-k grid) | `figures/s2_grid_search_ccc.pdf` | `entropy_llm/entropy_hf.ipynb`, section 1 |
| Supplementary Fig. S3 (plug-in vs. Miller–Madow) | `figures/s3_plug_in_vs_corrected_conv_scatter.pdf` | `entropy_stability/determine_stability.ipynb` |
| Supplementary Fig. S4 (French and Spanish) | `figures/s4_french_spanish_convergence.pdf` | `entropy_stability/determine_stability.ipynb` |
| Supplementary Fig. S5 (JSD by quartile) | `figures/s5_jsd_by_quartile.pdf` | `entropy_llm/entropy_hf.ipynb`, section 3 |
| Supplementary Fig. S6 (GPT-4o sampling convergence) | `figures/s6_llm_convergence.pdf` | `entropy_llm/entropy_gpt4o.ipynb` |
| Supplementary Fig. S7 (mixed-language filter) | `figures/s7_mixed_language_cleaning.pdf` | `entropy_llm/model_comparison.ipynb` |
| Supplementary Table S2 (retained probability mass) | `entropy_llm/open_weight_results/captured_mass.csv` | `entropy_llm/model_comparison.ipynb` |

The reported LLM results are in `entropy_llm/open_weight_results/` (open-weight models, top-k 200, temperature 0.6)
and `entropy_llm/gpt4o_results/` (GPT-4o); the decoding grid search is in `entropy_llm/grid_search/`.
`entropy_llm/original_submission/` holds the results of the original submission.

## Repository structure

```
├── english_processed.csv, german_ready.csv       processed human responses
├── english_subsample_476.csv                     the 476 English sentences of the LLM analyses
├── reshape_datasets.py                           raw French / Spanish -> processed CSV
│
├── entropy_stability/                            human entropy stability
│   ├── entropy_processor.py                      bootstrap (FastEntropyAnalyzer), convergence detection
│   │                                             (EntropyPipeline), sensitivity analysis, figures
│   ├── get_entropy.ipynb                         1000-round bootstrap per language (plug-in and bias-corrected)
│   ├── determine_stability.ipynb                 convergence results, Figure 1, Figs. S1, S3, S4
│   ├── bc_comparison_supplementary.csv           plug-in vs. bias-corrected table
│   └── sensitivity_{german,english}.csv          convergence sensitivity grid (Fig. S1)
│
├── entropy_llm/                                  LLM entropy and comparison with humans
│   ├── entropy_llms_utils.py                     GPT-4o and Hugging Face entropy, grid search, JSD,
│   │                                             mixed-language filter, LLM bootstrap
│   ├── llm_plots.py                              figures of the LLM analyses
│   ├── entropy_gpt4o.ipynb                       GPT-4o predictions, JSD, mixed-language check,
│   │                                             sampling convergence (Fig. S6)
│   ├── entropy_hf.ipynb                          Hugging Face predictions, decoding grid search (Fig. S2), JSD (Fig. S5)
│   ├── model_comparison.ipynb                    results table, Figure 2, mixed-language comparison (Fig. S7)
│   ├── open_weight_results/                      reported results of the open-weight models (top-k 200, T = 0.6)
│   ├── gpt4o_results/                            reported GPT-4o results
│   ├── grid_search/                              decoding grid search (Fig. S2)
│   ├── original_submission/                      results of the original submission
│   └── README.md                                 details on the LLM analyses and result files
│
└── figures/                                      article and supplementary figures (PDF; Figure 2 as PNG)
```

## Reproducing the stability analysis

The bootstrap output of `get_entropy.ipynb` (`Results_Python`, `Results_Python_BC` per language) is too large for
the repository. Run `entropy_stability/get_entropy.ipynb` first: it writes the output to `human_bootstrap/` in the
repository root, where `determine_stability.ipynb` reads it.
Figure 1 and Figs. S1, S3 and S4 need this output; Fig. S4 also needs the French and Spanish files (see Data). The
sensitivity grid itself is saved in `entropy_stability/sensitivity_*.csv`, so only missing grid cells are recomputed;
the trajectories it uses are cached in `entropy_stability/cache/` (not included in the repository) after the first run.

## Setup

Python ≥ 3.11. Dependencies are listed in `pyproject.toml` (locked in `uv.lock`):

```bash
uv sync                  # or pip-install the packages listed in pyproject.toml
uv run jupyter lab
```

Run the notebooks from their own folder (`entropy_stability/` or `entropy_llm/`); paths are relative to it.

**API keys and tokens** are read from the environment and never stored in the code:
- `OPENAI_API_KEY`: GPT-4o runs ([platform.openai.com](https://platform.openai.com)). The saved results are
  reused, so re-running `entropy_gpt4o.ipynb` makes no API calls.
- `HF_TOKEN`: the gated Llama-2 models ([huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)).

The Hugging Face predictions need a GPU for the Llama models. `entropy_hf.ipynb` runs locally, in Google Colab or
on Kaggle: in the cloud it clones this repository itself and reads `HF_TOKEN` from the notebook secrets.
