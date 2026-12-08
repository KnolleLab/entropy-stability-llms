"""Entropy of sentence completions: humans, GPT-4o (OpenAI API) and Hugging Face models."""
import ast
import re
import string
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import entropy, pearsonr, spearmanr


# =============================================================================
# Shared helpers
# =============================================================================

@lru_cache(maxsize=None)
def _openai_client():
    """OpenAI client, created on first use; reads the key from OPENAI_API_KEY."""
    from openai import OpenAI
    return OpenAI()


class Config:
    """GPT-4o prompt and decoding settings."""

    def __init__(self, content_template, system_msg, temperature=1.5, max_tokens=4):
        self.content_template = content_template
        self.system_msg = system_msg
        self.temperature = temperature
        self.max_tokens = max_tokens

    def make_user_prompt(self, sentence):
        return {"role": "user", "content": self.content_template.format(sentence=sentence)}


def _clean_token_probs(tokens_and_probs):
    """Lowercase tokens, drop non-letters, merge tokens that become the same word, renormalise."""
    clean = {}
    for token, prob in tokens_and_probs:
        word = re.sub(r'[^a-zA-ZäöüÄÖÜß]', '', token.lower().strip())
        if word:
            clean[word] = clean.get(word, 0) + prob
    total = sum(clean.values())
    if total > 0:
        clean = {w: p / total for w, p in clean.items()}
    return clean


def lins_ccc(y_true, y_pred):
    """Lin's concordance correlation coefficient (agreement with the identity line); NaN pairs are dropped."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    keep = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[keep], y_pred[keep]
    if y_true.size < 2 or y_true.var() == 0 or y_pred.var() == 0:
        return np.nan
    r = np.corrcoef(y_true, y_pred)[0, 1]
    return float(2 * r * y_true.std() * y_pred.std()
                 / (y_true.var() + y_pred.var() + (y_true.mean() - y_pred.mean()) ** 2))


# numpy 2.x writes scalars as "np.float32(0.27)", which literal_eval rejects
_NP_SCALAR = re.compile(r'np\.float(?:32|64)\(([^)]*)\)')


def parse_probs(value):
    """A dict or list stored as text in the CSVs -> the object (dicts pass through, unparseable -> None)."""
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str):
        return None
    try:
        return ast.literal_eval(_NP_SCALAR.sub(r'\1', value))
    except (ValueError, SyntaxError):
        return None


def _by_entropy_quartile(df, entropy_col, value_col, **aggs):
    """Aggregate value_col per human-entropy quartile, with the entropy range of each quartile."""
    valid = df[[entropy_col, value_col]].dropna().copy()
    valid['entropy_quartile'] = pd.qcut(valid[entropy_col], q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
    groups = valid.groupby('entropy_quartile', observed=True)
    summary = groups[value_col].agg(**aggs).reset_index()
    ranges = groups[entropy_col].agg(['min', 'max'])
    summary['entropy_range'] = (ranges['min'].round(2).astype(str) + '–'
                                + ranges['max'].round(2).astype(str)).to_numpy()
    return summary


# =============================================================================
# Human entropy
# =============================================================================

def get_human_entropy(df, sentence_col='sentence', response_col='sp_response'):
    """One row per sentence: the human responses, their probabilities and their entropy (bits)."""
    rows = []
    for sentence, responses in df.groupby(sentence_col, sort=False)[response_col]:
        counts = responses.value_counts()
        p = counts / counts.sum()
        rows.append({"sentence": sentence, "words": [p.index.tolist()],
                     "probability": [p.values.tolist()], "entropy": entropy(p, base=2)})
    return pd.DataFrame(rows)


# =============================================================================
# GPT-4o
# =============================================================================

def get_gpt4_freqs(sentence, config, n=100):
    """Sampling-based: entropy of the first words of n GPT-4o completions."""
    completion = _openai_client().chat.completions.create(
        model="gpt-4o",
        messages=[config.system_msg, config.make_user_prompt(sentence)],
        logprobs=False, max_tokens=config.max_tokens, n=n,
        temperature=config.temperature, stop=["\n", " "],
    )
    words = [c.message.content.strip().translate(str.maketrans('', '', string.punctuation)).lower()
             for c in completion.choices if c.message.content is not None]
    probs = {word: count / n for word, count in Counter(words).items()}
    return probs, entropy(list(probs.values()), base=2)


def logprobs_completions(sentence, config):
    """Logit-based: entropy of GPT-4o's top-20 first tokens, plus the probability mass they hold."""
    response = _openai_client().chat.completions.create(
        model="gpt-4o",
        messages=[config.system_msg, config.make_user_prompt(sentence)],
        max_tokens=config.max_tokens, temperature=config.temperature,
        logprobs=True, top_logprobs=20,
    )
    top = response.choices[0].logprobs.content[0].top_logprobs
    token_probs = {t.token: np.exp(t.logprob) for t in top}
    probs = _clean_token_probs(token_probs.items())
    return probs, entropy(list(probs.values()), base=2), sum(token_probs.values())


def store_predictions(df, config, pred_function, entropy_col, probs_col, raw_mass_col=None):
    """Add GPT-4o entropy and probabilities for every sentence (and the top-20 mass if raw_mass_col is set)."""
    df[entropy_col] = np.nan
    df[probs_col] = None
    if raw_mass_col:
        df[raw_mass_col] = np.nan
    for index, sentence in df['sentence'].items():
        print("Processing sentence:", sentence)
        probs, ent, *mass = pred_function(sentence, config)
        if not probs:
            print(f"No valid tokens found for sentence: {sentence}")
            continue
        df.at[index, entropy_col] = ent
        df.at[index, probs_col] = probs
        if raw_mass_col:
            df.at[index, raw_mass_col] = mass[0]
    return df


def analyse_top20_truncation(df, human_entropy_col='entropy', raw_mass_col='top20_mass'):
    """Top-20 captured probability mass by human-entropy quartile."""
    summary = _by_entropy_quartile(df, human_entropy_col, raw_mass_col, mean_raw_mass='mean',
                                   sd_raw_mass='std', min_raw_mass='min', n_sentences='count')
    severe = (df[raw_mass_col] < 0.5).sum()
    if severe:
        print(f"WARNING: {severe} sentences have <50% probability mass captured by top-20 tokens.")
    print("\nTop-20 truncation summary by human entropy quartile:")
    print(summary[['entropy_quartile', 'entropy_range', 'mean_raw_mass', 'sd_raw_mass',
                   'min_raw_mass', 'n_sentences']].to_string(index=False))
    return summary


# =============================================================================
# Hugging Face models
# =============================================================================

def get_hf_model_entropy(sentence, model, tokenizer, temperature=1.0, top_k=70):
    """
    Entropy of the model's next word: top-k next tokens (masked LMs: the <mask> position), temperature-scaled
    and renormalised. Also returns the share of the full probability mass inside the top-k.
    """
    import torch

    # The raw fragment without special tokens, so the model simply continues it
    inputs = tokenizer(sentence, return_tensors='pt', add_special_tokens=False)
    inputs = {k: inputs[k].to(model.device) for k in ('input_ids', 'attention_mask')}
    with torch.no_grad():
        logits = model(**inputs).logits

    ids = inputs['input_ids']
    if tokenizer.mask_token_id and tokenizer.mask_token_id in ids:
        logits = logits[0, torch.where(ids == tokenizer.mask_token_id)[1], :].squeeze()
    else:
        logits = logits[0, -1, :]
    logits = logits.float()      # fp32 for the softmax (and numpy has no bfloat16)

    topk_logits, topk_ids = torch.topk(logits, top_k)
    topk_mass = float(torch.softmax(logits / temperature, dim=-1)[topk_ids].sum().item())
    topk_probs = torch.softmax(topk_logits / temperature, dim=-1).cpu().numpy()
    tokens = [tokenizer.decode([i.item()]) for i in topk_ids]

    probs = _clean_token_probs(zip(tokens, topk_probs))
    return probs, entropy(list(probs.values()), base=2), topk_mass


def store_hf_predictions(df, model, tokenizer, temperature=1.0, top_k=70, save_path=None, save_every=50):
    """
    Add predicted entropy, probabilities and top-k mass for every sentence without a prediction yet,
    so a partial result resumes. Checkpoints to save_path; Ctrl+C keeps what is done.
    """
    df = df.copy()
    for col, default in (('predicted entropy', np.nan), ('predicted probs', None), ('topk_raw_mass', np.nan)):
        if col not in df.columns:
            df[col] = default

    todo = df.index[df['predicted entropy'].isna()]
    if len(todo) < len(df):
        print(f"Resuming: {len(df) - len(todo)} of {len(df)} sentences already have predictions.")
    if len(todo) == 0:
        return df

    start, count = time.time(), 0
    try:
        for count, index in enumerate(todo, 1):
            sentence = df.at[index, 'sentence']
            probs, ent, mass = get_hf_model_entropy(sentence, model, tokenizer, temperature, top_k)
            if probs:
                df.at[index, 'predicted entropy'] = ent
                df.at[index, 'predicted probs'] = probs
                df.at[index, 'topk_raw_mass'] = mass
            else:
                print(f"\nNo valid tokens found for sentence: {sentence}")
            elapsed = time.time() - start
            print(f"\r[{count}/{len(todo)}] {elapsed:.0f}s, ETA {elapsed / count * (len(todo) - count):.0f}s",
                  end='', flush=True)
            if save_path and count % save_every == 0:
                df.to_csv(save_path, index=False)
    except KeyboardInterrupt:
        print(f"\nInterrupted after {count} of {len(todo)} sentences.")

    if save_path:
        df.to_csv(save_path, index=False)
        print(f"\nSaved {int(df['predicted entropy'].notna().sum())} of {len(df)} sentences to {save_path}")
    return df


def run_hf_grid_search(df, model, tokenizer, temperatures, top_k_values, n_sentences=None, random_state=42):
    """CCC, correlations, MAE, bias and captured mass for every temperature × top-k, on a sentence subsample."""
    sub = df.dropna(subset=['entropy'])
    if n_sentences is not None:
        sub = sub.sample(min(n_sentences, len(sub)), random_state=random_state)
    human = sub['entropy'].values

    results = []
    combos = [(t, k) for t in temperatures for k in top_k_values]
    for i, (temp, k) in enumerate(combos, 1):
        print(f"[{i}/{len(combos)}] temperature={temp}, top_k={k} ...", end=" ", flush=True)
        out = [get_hf_model_entropy(s, model, tokenizer, temperature=temp, top_k=k) for s in sub['sentence']]
        preds = np.array([o[1] for o in out])
        errors = preds - human
        res = {'temperature': temp, 'top_k': k,
               'ccc': lins_ccc(human, preds),
               'spearman_rho': spearmanr(human, preds)[0],
               'pearson_r': pearsonr(human, preds)[0],
               'mae': np.mean(np.abs(errors)),
               'bias': errors.mean(),
               'mean_topk_raw_mass': np.mean([o[2] for o in out])}
        print(f"CCC={res['ccc']:.3f}  ρ={res['spearman_rho']:.3f}  r={res['pearson_r']:.3f}  "
              f"MAE={res['mae']:.3f}  bias={res['bias']:.3f}")
        results.append({key: (round(float(v), 4) if key not in ('temperature', 'top_k') else v)
                        for key, v in res.items()})
    return pd.DataFrame(results).sort_values('ccc', ascending=False).reset_index(drop=True)


# =============================================================================
# Jensen-Shannon divergence
# =============================================================================

def _jsd_bits(p_dict, q_dict):
    """Jensen-Shannon divergence (bits) between two word -> probability dicts."""
    if not p_dict or not q_dict:
        return np.nan
    vocab = sorted(set(p_dict) | set(q_dict))
    p = np.array([p_dict.get(w, 0.0) for w in vocab], dtype=float)
    q = np.array([q_dict.get(w, 0.0) for w in vocab], dtype=float)
    p = p / p.sum() if p.sum() > 0 else p
    q = q / q.sum() if q.sum() > 0 else q
    return float(jensenshannon(p, q, base=2) ** 2)     # scipy returns the square root


def add_jsd_column(df, model_probs_col, human_words_col='words', human_probs_col='probability',
                   jsd_col='jsd_bits'):
    """JSD between the human response distribution and the model's, per sentence."""
    def row_jsd(row):
        words, probs = parse_probs(row[human_words_col]), parse_probs(row[human_probs_col])
        model = parse_probs(row[model_probs_col])
        if not (isinstance(words, list) and isinstance(probs, list) and isinstance(model, dict)):
            return np.nan
        return _jsd_bits(dict(zip(words[0], probs[0])), model)

    df = df.copy()
    df[jsd_col] = df.apply(row_jsd, axis=1)
    return df


def summarise_jsd_by_entropy(df, entropy_col='entropy', jsd_col='jsd_bits'):
    """Mean, SD and N of JSD per human-entropy quartile."""
    summary = _by_entropy_quartile(df, entropy_col, jsd_col, mean_jsd='mean', sd_jsd='std', n='count')
    print("\nJSD by human entropy quartile:")
    print(summary[['entropy_quartile', 'entropy_range', 'mean_jsd', 'sd_jsd', 'n']].to_string(index=False))
    return summary


def build_jsd_summary(jsd_results):
    """Stack the quartile summaries of {(language, model): JSD frame} into one table."""
    return pd.concat([summarise_jsd_by_entropy(df).assign(language=lang, model=name)
                      for (lang, name), df in jsd_results.items()], ignore_index=True)


# =============================================================================
# Mixed-language tokens
# =============================================================================

# English closed-class words that are not valid German completions. Words that are also German
# ('all', 'also', 'an', 'her', 'in', 'so', 'was', 'will') are deliberately left out.
_ENGLISH_FUNCTION_WORDS = frozenset({
    'the', 'a', 'this', 'that', 'these', 'those', 'is', 'are',
    'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
    'would', 'could', 'should', 'may', 'might', 'shall', 'to', 'of',
    'for', 'on', 'with', 'at', 'by', 'from', 'up', 'about', 'into',
    'through', 'during', 'before', 'after', 'above', 'below', 'between', 'out',
    'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there',
    'each', 'every', 'both', 'few', 'more', 'most', 'other', 'some',
    'such', 'own', 'same', 'than', 'too', 'very', 'just', 'now',
    'he', 'she', 'it', 'we', 'they', 'me', 'him', 'us', 'them', 'my',
    'his', 'its', 'our', 'your', 'their', 'what', 'which', 'who', 'whom',
    'when', 'where', 'why', 'how', 'not', 'no', 'nor', 'but', 'yet', 'or',
    'and', 'if', 'as', 'because', 'while', 'although', 'though', 'since',
    'until', 'unless', 'without', 'within', 'maybe',
})
_LANG_WORD = {'de': re.compile(r'^[a-zA-ZäöüÄÖÜß]+$'), 'en': re.compile(r'^[a-zA-Z]+$')}


def filter_mixed_language_tokens(probs, lang='de'):
    """
    Drop words from the other language (German: non-German characters and English function words; English:
    non-ASCII letters) and renormalise. Returns (kept, flagged); kept is the input if everything is flagged.
    """
    if not probs or lang not in _LANG_WORD:
        return probs, {}
    flagged = {w: p for w, p in probs.items()
               if not _LANG_WORD[lang].match(w) or (lang == 'de' and w.lower() in _ENGLISH_FUNCTION_WORDS)}
    kept = {w: p for w, p in probs.items() if w not in flagged}
    if not kept:
        return probs, flagged
    total = sum(kept.values())
    return ({w: p / total for w, p in kept.items()} if total > 0 else kept), flagged


def compute_entropy_filtered(df, lang, probs_col='probs_freq', verbose=True):
    """Add the filtered distribution, its entropy, and the number and mass of flagged words per sentence."""
    df = df.copy()
    results = []
    for probs in df[probs_col].map(parse_probs):
        if not isinstance(probs, dict):
            results.append((None, np.nan, {}))
            continue
        kept, flagged = filter_mixed_language_tokens(probs, lang=lang)
        results.append((kept, entropy(list(kept.values()), base=2) if kept else np.nan, flagged))

    df[f'{probs_col}_filtered'] = [r[0] for r in results]
    df[f'entropy_{probs_col}_filtered'] = [r[1] for r in results]
    df[f'{probs_col}_n_flagged'] = [len(r[2]) for r in results]
    df[f'{probs_col}_flagged_mass'] = [sum(r[2].values()) for r in results]

    if verbose:
        n = len(df)
        affected = (df[f'{probs_col}_n_flagged'] > 0).sum()
        top = Counter(w for r in results for w in r[2]).most_common(10)
        print(f"\nMixed-language token report (lang='{lang}', probs_col='{probs_col}'):")
        print(f"  Sentences with ≥1 flagged token: {affected}/{n} ({100 * affected / n:.1f}%)")
        print(f"  Mean flagged mass per sentence:  {df[f'{probs_col}_flagged_mass'].sum() / n:.4f}")
        if top:
            print("  Top-10 most flagged tokens:")
            for word, count in top:
                print(f"    '{word}': {count} sentences")
    return df


def build_cleaning_comparison(specs, human_col='entropy'):
    """
    Entropy before and after removing other-language words, one row per sentence per model.
    specs: (model, language, DataFrame, lang code, probability column).
    """
    rows = []
    for model, language, df, lang_code, probs_col in specs:
        for idx, row in df.iterrows():
            probs = parse_probs(row[probs_col])
            if not isinstance(probs, dict) or not probs or sum(probs.values()) <= 0:
                continue
            total = sum(probs.values())
            raw = {w: p / total for w, p in probs.items()}
            cleaned, flagged = filter_mixed_language_tokens(raw, lang=lang_code)
            rows.append({'model': model, 'language': language, 'lang_code': lang_code, 'sentence_index': idx,
                         'human_entropy': row.get(human_col, np.nan),
                         'entropy_raw': entropy(list(raw.values()), base=2),
                         'entropy_cleaned': entropy(list(cleaned.values()), base=2),
                         'flagged_mass': sum(flagged.values()), 'n_flagged': len(flagged),
                         'n_tokens_raw': len(raw), 'n_tokens_cleaned': len(cleaned)})
    out = pd.DataFrame(rows)
    out['delta'] = out['entropy_cleaned'] - out['entropy_raw']
    return out


def cleaning_metrics(comparison):
    """Per model and language: how much cleaning changed model entropy, and agreement with humans before/after."""
    rows = []
    for (model, language), g in comparison.groupby(['model', 'language'], sort=False):
        raw, cleaned, delta = (g[c].to_numpy(dtype=float) for c in ('entropy_raw', 'entropy_cleaned', 'delta'))
        touched = g['n_flagged'].to_numpy() > 0
        rec = {'model': model, 'language': language, 'n': len(g),
               'n_affected': int(touched.sum()),
               'pct_affected': round(100.0 * touched.mean(), 1),
               'mean_flagged_mass': round(float(g['flagged_mass'].mean()), 4),
               'max_flagged_mass': round(float(g['flagged_mass'].max()), 4),
               'mean_delta': round(float(delta.mean()), 4),
               'sd_delta': round(float(delta.std(ddof=1)), 4),
               'max_abs_delta': round(float(np.abs(delta).max()), 4),
               'r_raw_cleaned': round(float(pearsonr(raw, cleaned)[0]), 5),
               'rho_raw_cleaned': round(float(spearmanr(raw, cleaned)[0]), 5)}
        h = g['human_entropy'].to_numpy(dtype=float)
        ok = ~np.isnan(h)
        if ok.sum() > 2:
            rec.update({'rho_human_raw': round(float(spearmanr(h[ok], raw[ok])[0]), 4),
                        'rho_human_cleaned': round(float(spearmanr(h[ok], cleaned[ok])[0]), 4),
                        'ccc_human_raw': round(float(lins_ccc(h[ok], raw[ok])), 4),
                        'ccc_human_cleaned': round(float(lins_ccc(h[ok], cleaned[ok])), 4)})
        rows.append(rec)
    return pd.DataFrame(rows)


# =============================================================================
# LLM sampling convergence (same bootstrap pipeline as the human data)
# =============================================================================

def llm_probs_to_long(df, probs_col='probs_freq_cfreq', n=100):
    """Sampling distributions -> one row per completion (count = round(p * n)), the human-data format."""
    rows = []
    for sentence, probs in zip(df['sentence'], df[probs_col].map(parse_probs)):
        if not isinstance(probs, dict):
            continue
        for word, prob in probs.items():
            count = round(float(prob) * n)
            if isinstance(word, str) and word.strip() and count > 0:
                rows.extend([{'sentence': sentence, 'sp_response': word}] * count)
    return pd.DataFrame(rows)


def run_llm_bootstrap_pipeline(csv_path, language, probs_col='probs_freq_cfreq', rounds=1000,
                               bias_correction=True):
    """Run the human bootstrap and convergence analysis (entropy_stability) on GPT-4o sampling output."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'entropy_stability'))
    from entropy_processor import Config as StabilityConfig, FastEntropyAnalyzer, EntropyPipeline

    lang = language.lower()
    long_csv = Path(f'llm_long_{lang}_sampling_prompt2.csv')
    out_dir = Path(f'llm_bootstrap_{lang}_sampling_prompt2')

    llm_long = llm_probs_to_long(pd.read_csv(csv_path), probs_col=probs_col)
    llm_long.to_csv(long_csv, index=False)
    print(f"{language}: {len(llm_long)} rows, {llm_long['sentence'].nunique()} sentences -> {long_csv}")

    cfg = StabilityConfig(data_dir=out_dir, n_responses_threshold=50, slope_thresh=0.005,
                          consecutive=3, window=5, bias_correction=bias_correction)
    FastEntropyAnalyzer(str(long_csv), str(out_dir), cfg).run_fast_simulation(rounds=rounds)

    pipeline = EntropyPipeline(cfg)
    pipeline.analyse_category_streaming(pipeline.get_all_ids())
    print(pipeline.summarize_convergence_report())     # also sets the quantiles the convergence plot uses
    return pipeline
