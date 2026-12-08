# LLM entropy

Sentence-level entropy predicted by language models for the 476 German sentences with at least 100 human
responses and a random subsample of 476 English sentences, compared with human entropy.

## Models and methods

| Model | Checkpoint | Method |
|-------|------------|--------|
| GPT-4o | OpenAI API | sampling (100 completions per sentence) and logit (top-20 log-probabilities) |
| GPT-2 | `gpt2-xl` / `dbmdz/german-gpt2` | logit |
| RoBERTa / GottBERT | `roberta-base` / `TUM/GottBERT_base_best` | logit (masked LM) |
| Llama-2-7B | `meta-llama/Llama-2-7b-hf` | logit |
| Llama-2-7B-chat | `meta-llama/Llama-2-7b-chat-hf` | logit |
| Qwen-2.5-1.5B | `Qwen/Qwen2.5-1.5B` | logit |

**Logit-based** entropy is computed over the top-k next tokens (temperature-scaled, renormalised); `topk_raw_mass`
is the share of the full probability mass inside the top-k. **Sampling-based** entropy (GPT-4o) uses the word
frequencies of 100 completions. GPT-4o prompts: `cfreq` (prompt 2, used in the paper), `clog` (prompt 1) and `null`
(control).

## Notebooks

- `entropy_gpt4o.ipynb`: GPT-4o predictions for all prompts and both methods, top-20 truncation, JSD by human
  entropy quartile, mixed-language check and sampling convergence through the human bootstrap pipeline (Supplementary Fig. S6).
- `entropy_hf.ipynb`: decoding grid search (temperature × top-k) on Llama-2-7B and Qwen2.5-1.5B, 75 sentences per
  language (Supplementary Fig. S2). The setting used for all open-weight models is the cell with the highest CCC
  averaged over both models and both languages: top-k 200, T = 0.6. Then predictions for every Hugging Face model
  (one section per model, both languages) and JSD (Fig. S5). Existing result files are reused, not recomputed.
- `model_comparison.ipynb`: the results table (Bias / MAE / CCC, best per dataset in bold; saved as
  `model_comparison_table.csv` and `.xlsx`), captured mass, Figure 2 (GPT-4o sampling vs. Llama-2-7B) and the
  mixed-language comparison (Fig. S7); also the results of the original submission.

Computation is in `entropy_llms_utils.py`, figures in `llm_plots.py`.

## Result folders

| Folder | Content |
|--------|---------|
| `open_weight_results/` | **reported results** of the open-weight models at top-k 200, T = 0.6 (selected by the grid search), the results table (`model_comparison_table.csv/.xlsx`), captured mass, JSD by quartile and the mixed-language filter |
| `gpt4o_results/` | **reported results** of GPT-4o (sampling and logit), and the same with mixed-language tokens filtered out (`*_filtered.csv`) |
| `grid_search/` | decoding grid search, temperature × top-k (`grid_search_<model>_<language>[_fine].csv`) |
| `original_submission/` | results of the original submission (top-k 70) |

`open_weight_results/` has a `run_settings.json` with the temperature and top-k its files were made with.
Prediction files are named `<model>_<language>_entropy.csv` and hold the human `words`, `probability` and
`entropy` per sentence plus the model's `predicted entropy`, `predicted probs` and `topk_raw_mass`.

`llm_long_{english,german}_sampling_prompt2.csv` are the GPT-4o completions in long format, the input of the
sampling-convergence analysis (Fig. S6).
