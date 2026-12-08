from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from itertools import product

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
import os
import pandas as pd
import seaborn as sns
from scipy.stats import entropy, pearsonr


class Config:
    """
    Configuration settings for entropy analysis pipelines: 
    FastEntropyAnalyzer
    
    Parameters
    ----------
    data_dir : Path
        Directory containing entropy simulation results.
    results_dir : Path, optional
        Directory for saving analysis results. Defaults to data_dir.
    bootstrap_prefix : str
        Prefix for bootstrap result filenames (default: "Sentence_").
    info_suffix : str
        Suffix for info CSV files (default: "_info.csv").
    n_responses_per_iter : int
        Number of responses added per iteration in simulations (default: 1).
    consecutive : int
        Number of consecutive iterations required for convergence detection (default: 3).
    slope_thresh : float
        Maximum absolute slope threshold for convergence (default: 0.001).
    n_responses_threshold : int
        Minimum number of responses required per sentence (default: 100).
    bias_correction : bool
        Whether to apply Miller-Madow bias correction to entropy estimates (default: True).
        When True, adds (K-1)/(2N) to the plug-in Shannon entropy estimate,
        where K is the number of unique response types and N is the sample size.
        This corrects for systematic underestimation at small sample sizes.

    Attributes
    ----------
    color_palette : dict
        Color scheme for visualizations with keys: 'english', 'german', 'non_converged'.
    
    """
    
    def __init__(
        self,
        data_dir: Path = Path(r"results_python"),
        results_dir: Optional[Path] = None,
        bootstrap_prefix: str = "Sentence_",
        info_suffix: str = "_info.csv",
        n_responses_per_iter: int = 1,
        consecutive: int = 3,
        window: int = 5,
        slope_thresh: float = 0.001,
        n_responses_threshold: int = 100,
        bias_correction: bool = True,
    ):
        self.data_dir = data_dir
        self.results_dir = results_dir or data_dir
        self.bootstrap_prefix = bootstrap_prefix
        self.info_suffix = info_suffix
        self.n_responses_per_iter = n_responses_per_iter
        self.slope_thresh = slope_thresh
        self.consecutive = consecutive
        self.window = window
        self.n_responses_threshold = n_responses_threshold
        self.bias_correction = bias_correction

        self.color_palette = {
            'english': '#029E73',      # Teal/green  (Wong 2011)
            'german': '#CC78BC',       # Reddish purple (Wong 2011)
            'french': '#0072B2',       # Blue (Wong 2011)
            'spanish': '#E69F00',      # Orange (Wong 2011)
            'non_converged': '#4A4A4A' # Dark gray
        }

# Miller-Madow bias correction helper
def miller_madow_correction_term(counts_matrix: np.ndarray) -> np.ndarray:
    # N: total responses at each step (rounds, iterations)
    N = counts_matrix.sum(axis=2)

    # K: number of unique response types observed so far (non-zero counts)
    K = (counts_matrix > 0).sum(axis=2).astype(float)

    # Correction in bits (ln2 for the conversion from nats to bits): (K-1) / (2 * N * ln2) 
    # Safe division: where N==0, correction is 0
    with np.errstate(divide='ignore', invalid='ignore'):
        correction_term = np.where(N > 0, (K - 1) / (2 * N * np.log(2)), 0.0)

    return correction_term

class FastEntropyAnalyzer:
    """
    This class computes entropy trajectories for text responses using a
    bootstrap approach. It simulates how entropy changes as more responses
    are accumulated, enabling analysis of entropy stability.
    
    Parameters
    file_path : str
        Path to input data file (.csv or .xlsx).
    output_folder : str
        Directory for saving simulation results.
    config : Config
        Configuration object with analysis parameters.
    seed : int
        Random seed for reproducibility (default: 123).
    sentence_col : str
        Column name for sentence/stimulus text (default: "sentence").
    response_col : str
        Column name for response text (default: "sp_response").
    
    Attributes
    processed_data : pd.DataFrame
        Preprocessed data with standardized column names.
    all_info : list
        Summary information for all processed sentences.
    """
    
    def __init__(
        self,
        file_path: str,
        output_folder: str,
        config: Config,
        seed: int = 123,
        sentence_col: str = "sentence",
        response_col: str = "sp_response"
    ):
        self.file_path = file_path
        self.output_folder = output_folder
        self.config = config
        self.seed = seed
        self.sentence_col = sentence_col
        self.response_col = response_col
        np.random.seed(self.seed)
        
        if not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder)
            
        self.all_low_info: List[Dict] = []
        self.all_medium_info: List[Dict] = []
        self.all_high_info: List[Dict] = []
        self.all_info: List[Dict] = []

    def load_and_preprocess(self) -> pd.DataFrame:
        """
        Load and preprocess input data file. 
        Each unique sentence is assigned a numeric ID.
        
        Returns
        pd.DataFrame
            Preprocessed data with columns: 'sentence', 'text_response', 'Sentence_ID'.
        
        """
        print(f"Loading data from {self.file_path}...")
        
        # Load data based on file extension
        if self.file_path.endswith('.csv'):
            df = pd.read_csv(self.file_path, keep_default_na=False, na_values=[""])
        elif self.file_path.endswith('.xlsx'):
            df = pd.read_excel(self.file_path)
        else:
            raise ValueError("Unsupported file format. Please use .csv or .xlsx")
        
        # Define candidate column names for flexible matching
        sentence_candidates = [self.sentence_col, "sentence", "sentence_text", "stimulus"]
        response_candidates = [self.response_col, "sp_response", "text_response", "response", "answer"]

        def pick(col_list: List[str]) -> str:
            """Select first matching column from candidates."""
            for col in col_list:
                if col in df.columns:
                    return col
            raise KeyError(f"None of {col_list} found. Available columns: {df.columns.tolist()}")

        sentence_col = pick(sentence_candidates)
        response_col = pick(response_candidates)

        # Standardize column names
        processed_data = df[[sentence_col, response_col]].copy()
        processed_data = processed_data.rename(
            columns={sentence_col: "sentence", response_col: "text_response"}
        )

        # Drop rows with missing or empty responses (e.g. empty-string keys
        # saved as NaN when re-reading CSVs with na_values=[""])
        processed_data = processed_data.dropna(subset=['text_response'])
        processed_data = processed_data[processed_data['text_response'].astype(str).str.strip() != '']

        # Create numeric Sentence_ID
        processed_data = processed_data.sort_values(by='sentence')
        ids, _ = pd.factorize(processed_data['sentence'], sort=True)
        processed_data['Sentence_ID'] = ids + 1
        
        self.processed_data = processed_data
        
        # Save processed data
        processed_output_path = os.path.join(self.output_folder, "online_study_processed.csv")
        self.processed_data.to_csv(processed_output_path, index=False)
        
        return self.processed_data

    def run_fast_simulation(self, rounds: int = 1000) -> None:
        """
        Run vectorized bootstrap simulation for entropy calculation.
        
        For each sentence, this method:
        1. Encodes text responses as integers
        2. Generates random permutations of responses ('bootstrap rounds')
        3. Computes cumulative entropy at each step
        4. Saves entropy trajectories to CSV files
        
        Parameters
        ----------
        rounds : int
            Number of bootstrap iterations (default: 1000).
        
        """
        if not hasattr(self, 'processed_data'):
            self.load_and_preprocess()

        chunk_size = self.config.n_responses_per_iter
        grouped = self.processed_data.groupby('Sentence_ID')
        
        for sentence_id, group in grouped:
            responses = np.asarray(group['text_response'].values)
            
            # Encode string responses as integers
            unique_words, encoded_responses = np.unique(responses, return_inverse=True)
            n_unique = len(unique_words)  # Vocabulary size
            n_total = len(encoded_responses)  # Total responses for this sentence
            
            # Calculate total entropy using response counts
            counts = np.bincount(encoded_responses)
            total_entropy = entropy(counts, base=2)
            
            # Vectorized simulation
            num_iterations = n_total // chunk_size
            
            # Generate random permutations for all rounds at once: (rounds, n_total)
            rand_noise = np.random.rand(rounds, n_total)
            shuffle_indices = np.argsort(rand_noise, axis=1)
            
            # Apply shuffle to encoded responses
            # Shape: (rounds, n_total)
            shuffled_data = encoded_responses[shuffle_indices]
            
            # Convert to one-hot encoding for cumulative sum: (rounds, n_total, n_unique)
            eye = np.eye(n_unique)
            one_hot = eye[shuffled_data]
            
            # Cumulative counts along the response axis: (rounds, n_total, n_unique)
            cumulative_counts = np.cumsum(one_hot, axis=1)
            
            # Sample at chunk boundaries
            sample_indices = np.arange(chunk_size - 1, n_total, chunk_size)[:num_iterations]
            
            # Shape: (rounds, num_iterations, n_unique)
            valid_counts = cumulative_counts[:, sample_indices, :]

            # Compute entropy avoiding division by zero
            with np.errstate(divide='ignore', invalid='ignore'):
                row_sums = valid_counts.sum(axis=2, keepdims=True)
                probs = valid_counts / row_sums
                
                log_probs = np.log2(probs)
                log_probs[~np.isfinite(log_probs)] = 0
                
                # Shape: (rounds, num_iterations)
                entropy_matrix = -np.sum(probs * log_probs, axis=2)
            
            # Add Miller-Madow bias correction if enabled
            if self.config.bias_correction:
                correction = miller_madow_correction_term(valid_counts)
                entropy_matrix += correction
            # Save entropy results
            col_names = [f"Entropy_{i+1}" for i in range(num_iterations)]
            entropy_df = pd.DataFrame(entropy_matrix, columns=col_names)
            
            filename = f"Sentence_{sentence_id}_entropy_values.csv"
            entropy_df.to_csv(os.path.join(self.output_folder, filename), index=False)
            
            # Categorize by entropy level
            sentence_text = group['sentence'].iloc[0]
            if total_entropy <= 1.0:
                category = "low"
            elif total_entropy > 2.5:
                category = "high"
            else:
                category = "medium"
            
            info_entry = {
                'sentence_id': sentence_id,
                'sentence': sentence_text,
                'total_entropy': total_entropy,
                'category': category
            }
            
            # Save individual info file
            info_filename = f"Sentence_{sentence_id}_{category}_info.csv"
            pd.DataFrame([info_entry]).to_csv(
                os.path.join(self.output_folder, info_filename), index=False
            )
            
            self.all_info.append(info_entry)
            print(f"Processed Sentence {sentence_id} ({category})")

        self._save_csv(self.all_info, "all_info.csv")
        print("Fast processing complete.")

    def get_dataset_stats(self) -> Dict[str, Union[int, float]]:
        """
        Computes statistics on sentences that meet the minimum response
        threshold, including response counts and sentence lengths.
        
        Returns
        -------
        dict
            Dictionary containing summary statistics.
        """
        df = self.processed_data.copy()
        min_responses = self.config.n_responses_threshold
        resp_counts = df.groupby('sentence')['text_response'].size()

        kept = resp_counts[resp_counts >= min_responses]
        print(f"Kept {len(kept)} / {len(resp_counts)} sentences")

        sent_lengths = kept.index.to_series().astype(str).str.split().str.len()

        return {
            "n_sentences_kept": int(kept.shape[0]),
            "sentence_min_words": int(sent_lengths.min()) if len(sent_lengths) else np.nan,
            "sentence_max_words": int(sent_lengths.max()) if len(sent_lengths) else np.nan,
            "responses_mean": float(kept.mean()) if len(kept) else np.nan,
            "responses_sd": float(kept.std(ddof=1)) if len(kept) > 1 else np.nan,
            "responses_min": int(kept.min()) if len(kept) else np.nan,
            "responses_max": int(kept.max()) if len(kept) else np.nan,
        }

    def _save_csv(self, data: List[Dict], filename: str) -> None:
        """
        Save list of dictionaries to CSV file.
        
        Parameters
        ----------
        data : list of dict
            Data to save.
        filename : str
            Output filename.
        """
        path = os.path.join(self.output_folder, filename)
        if data:
            pd.DataFrame(data).to_csv(path, index=False)
        else:
            pd.DataFrame(
                columns=['sentence_id', 'sentence', 'total_entropy', 'category']
            ).to_csv(path, index=False)


class EntropyPipeline:
    """
    Analysis pipeline for entropy convergence detection and visualization.
    Loads pre-computed entropy simulations (from FastEntropyAnalyzer),
    analyzes convergence patterns, and generates visualizations.
    
    Convergence declared when the absolute slope remains below a threshold
    for a specified number of consecutive iterations.
    
    Parameters
    ----------
    cfg : Configuration object containing analysis parameters.
    """
    
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def load_sentence_entropy(self, sentence_id: int) -> pd.DataFrame:
        """
        Load bootstrap entropy matrix for a single sentence.
        
        Parameters
        ----------
        sentence_id : int
            Sentence identifier.
        
        Returns
        -------
        pd.DataFrame
            Entropy values with columns: Entropy_1, Entropy_2, ...,
            Sentence_ID, Bootstrap_Round.
        """
        entropy_path = self.cfg.data_dir / f"{self.cfg.bootstrap_prefix}{sentence_id}_entropy_values.csv"
        df = pd.read_csv(entropy_path)
        df["Sentence_ID"] = sentence_id
        df["Bootstrap_Round"] = np.arange(1, len(df) + 1)
        return df

    def get_all_ids(self) -> np.ndarray:
        """
        Get all sentence IDs from the all_info.csv file.
        
        Returns
        -------
        np.ndarray
            Array of sentence IDs (1 to max_id).
        """
        all_info_path = self.cfg.data_dir / "all_info.csv"
        df = pd.read_csv(all_info_path)
        max_id = df["sentence_id"].max()
        return np.arange(1, max_id + 1)
    
    def get_aggregated_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate mean and standard deviation of entropy across bootstrap rounds.
        
        Parameters
        df : pd.DataFrame
            Wide-format dataframe with Entropy_* columns.
        
        Returns
        pd.DataFrame
            Long-format dataframe with columns: Sentence_ID, Iteration,
            mean_entropy, sd_entropy.
        """
        # Identify entropy columns
        ent_cols = [c for c in df.columns if c.startswith("Entropy_")]
        
        # Calculate statistics grouped by sentence
        grouped = df.groupby("Sentence_ID")[ent_cols]
        means = grouped.mean()
        stds = grouped.std()
        
        # Melt to long format
        means_melted = means.reset_index().melt(
            id_vars="Sentence_ID",
            value_vars=ent_cols,
            var_name="Iteration_Str",
            value_name="mean_entropy"
        )
        stds_melted = stds.reset_index().melt(
            id_vars="Sentence_ID",
            value_vars=ent_cols,
            var_name="Iteration_Str",
            value_name="sd_entropy"
        )
        
        # Merge and extract iteration number
        summary = pd.merge(means_melted, stds_melted, on=["Sentence_ID", "Iteration_Str"])
        summary["Iteration"] = (
            summary["Iteration_Str"]
            .str.replace("Entropy_", "", regex=False)
            .astype(int)
        )
        summary = summary.drop(columns=["Iteration_Str"]).sort_values(["Sentence_ID", "Iteration"])
        
        return summary
    
    @staticmethod
    def summarise_global(mean_sentence: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the mean, standard deviation, and 95% confidence interval
        of entropy values at each iteration.
        
        Parameters
        ----------
        mean_sentence : pd.DataFrame
            Per-sentence entropy statistics with 'Iteration' and 'mean_entropy'.
        
        Returns
        -------
        pd.DataFrame
            Global statistics with columns: Iteration, global_mean_entropy,
            global_sd_entropy, n, se, lower, upper.
        """
        g = (
            mean_sentence.groupby("Iteration", observed=True, sort=False)
            .mean_entropy.agg(["mean", "std", "count"])
            .reset_index()
            .rename(columns={
                "mean": "global_mean_entropy",
                "std": "global_sd_entropy",
                "count": "n"
            })
        )
        g["se"] = g["global_sd_entropy"] / np.sqrt(g["n"])
        
        # 95% confidence interval
        margin = 1.96 * g["se"]
        g["lower"] = g["global_mean_entropy"] - margin
        g["upper"] = g["global_mean_entropy"] + margin
        
        return g

    def detect_convergence_windowed(
        self,
        df: pd.DataFrame,
        value_col: str = "mean_entropy",
    ) -> Tuple[Optional[int], np.ndarray]:
        """
        Detect convergence using windowed slope analysis. 
        Convergence is declared when the absolute slope (computed over a
        sliding window) remains below the threshold for a specified number
        of consecutive iterations.
        
        Parameters
        ----------
        df : pd.DataFrame
            Entropy trajectory with 'Iteration' and value column.
        value_col : str
            Column name for entropy values (default: "mean_entropy").

        Returns
        -------
        tuple
            (convergence_iteration, slope_array).
        """
        slope_thresh = self.cfg.slope_thresh
        
        x = df["Iteration"].to_numpy()
        y = df[value_col].to_numpy()

        # Calculate slope over window
        slope = np.full_like(y, np.nan, dtype=float)
        slope[self.cfg.window:] = (y[self.cfg.window:] - y[:-self.cfg.window]) / self.cfg.window

        small = np.abs(slope) < slope_thresh

        # Find consecutive runs of small slopes
        run = 0
        for i in range(len(x)):
            if not np.isfinite(slope[i]):
                continue
            run = run + 1 if small[i] else 0
            if run >= self.cfg.consecutive:
                return int(x[i - self.cfg.consecutive + 1]), slope
        
        return None, slope

    def analyse_category_streaming(
        self,
        sentence_ids,
        prefix: str = "Entropy_",
        verbose: bool = False,
    ) -> Dict[str, pd.DataFrame]:
        """
        Computes aggregated statistics, detects convergence for each sentence,
        and summarizes the results.

        Parameters
        ----------
        sentence_ids : iterable
            Sentence IDs to process (e.g. from get_all_ids()).
        prefix : str
            Column prefix that identifies entropy columns (default "Entropy_").
        verbose : bool
            Print keep/skip counts.

        Returns
        -------
        dict with keys "mean_sentence", "mean_total", "stability_results".
        Sets the same instance attributes as analyse_category.
        """
        threshold = self.cfg.n_responses_threshold
        kept_ids = []
        skipped = []
        agg_dfs = []

        for sid in sentence_ids:
            df = self.load_sentence_entropy(sid)
            entropy_cols = [c for c in df.columns if c.startswith(prefix)]
            responses = len(entropy_cols) * self.cfg.n_responses_per_iter
            if responses >= threshold:
                kept_ids.append(sid)
                agg_dfs.append(self.get_aggregated_stats(df))
            else:
                skipped.append(sid)

        if verbose:
            print(f"Keeping {len(agg_dfs)} sentences, skipping {len(skipped)} sentences.")

        self.kept_ids = kept_ids
        agg_dfs = [df for df in agg_dfs if not df.empty]
        self.mean_sentence = pd.concat(agg_dfs, ignore_index=True)
        self.mean_total = self.summarise_global(self.mean_sentence)

        results = []
        for sid in self.mean_sentence["Sentence_ID"].unique():
            sdf = self.mean_sentence.loc[
                self.mean_sentence["Sentence_ID"] == sid,
                ["Iteration", "mean_entropy"]
            ]
            conv_iter, slope = self.detect_convergence_windowed(sdf)
            valid_entropy = sdf["mean_entropy"].dropna()
            final_entropy = valid_entropy.iloc[-1] if not valid_entropy.empty else np.nan
            results.append({
                "Sentence_ID": sid,
                "Final_Entropy": final_entropy,
                "Convergence_Iteration": conv_iter,
                "Convergence_Slope": slope,
            })

        self.results = pd.DataFrame(results)
        n_total = len(self.results)
        n_nonconv = self.results["Convergence_Iteration"].isna().sum()
        pct_nonconv = 100.0 * n_nonconv / n_total if n_total > 0 else 0.0
        print(f"{pct_nonconv:.1f}% of sentences did not show convergence ({n_nonconv}/{n_total})")

        self.convs = [
            int(v) if not pd.isna(v) else None
            for v in self.results["Convergence_Iteration"]
        ]

        return {
            "mean_sentence": self.mean_sentence,
            "mean_total": self.mean_total,
            "stability_results": self.results,
        }

    def summarize_convergence_report(
        self,
        hi_thr: float = 2.5,
        lo_thr: float = 1.0,
        quantiles: Tuple[float, ...] = (0.5, 0.8, 0.9)
    ) -> Dict[str, Union[int, float, Dict]]:
        """
        Analyzes how many responses are needed for entropy to converge,
        with breakdowns by entropy level (high vs. low).
        
        Parameters
        ----------
        hi_thr : float
            Threshold for high-entropy sentences (default: 2.5).
        lo_thr : float
            Threshold for low-entropy sentences (default: 1.0).
        quantiles : tuple of float
            Quantiles to compute for responses needed (default: (0.5, 0.8, 0.9)).
        
        Returns
        -------
        dict
            Summary statistics including:
            - total_sentences: Total number of sentences
            - converged_sentences: Number that converged
            - percent_converged: Percentage that converged
            - q_converged_responses: Quantiles of responses needed
            - n_high_converged: High-entropy sentences that converged
            - n_low_converged: Low-entropy sentences that converged
            - high_mean_responses: Mean responses for high-entropy convergence
            - low_mean_responses: Mean responses for low-entropy convergence
        
        """
        if not hasattr(self, 'results'):
            raise RuntimeError("No results available. Run analyse_category() first.")

        df = self.results.copy()
        conv = df.dropna(subset=["Convergence_Iteration"]).copy()
        conv['responses_to_converge'] = (
            conv['Convergence_Iteration'] * self.cfg.n_responses_per_iter
        )

        # Compute quantiles
        qs = {}
        for q in quantiles:
            qs[q] = float(np.quantile(conv['responses_to_converge'], q)) if len(conv) > 0 else np.nan

        # Filter by entropy level
        high = conv[conv['Final_Entropy'] >= hi_thr]
        low = conv[conv['Final_Entropy'] <= lo_thr]

        summary = {
            'total_sentences': len(df),
            'converged_sentences': len(conv),
            'percent_converged': 100.0 * len(conv) / len(df) if len(df) > 0 else 0.0,
            'q_converged_responses': qs,
            'hi_thr': hi_thr,
            'lo_thr': lo_thr,
            'n_high_converged': len(high),
            'n_low_converged': len(low),
            'high_mean_responses': high['responses_to_converge'].mean() if len(high) > 0 else np.nan,
            'low_mean_responses': low['responses_to_converge'].mean() if len(low) > 0 else np.nan,
        }

        self.conv_quantiles = summary['q_converged_responses']
        return summary
    
    def get_max_responses_used(self) -> int:
        """
        Get the maximum number of responses used in entropy trajectories.
        
        Returns
        -------
        int
            Maximum response count (max iteration × responses per iteration).
        
        """
        if not hasattr(self, "mean_sentence"):
            raise RuntimeError("Run analyse_category() first.")

        max_iter = int(self.mean_sentence["Iteration"].max())
        return max_iter * self.cfg.n_responses_per_iter

    # Hyperparameter sensitivity analysis

    @staticmethod
    def _grid_key(window, slope_thresh, consecutive) -> Tuple[int, float, int]:
        """Hashable key for one grid cell, robust to CSV float round-tripping."""
        return (int(window), round(float(slope_thresh), 10), int(consecutive))

    def _sens_cache_path(self, prefix: str = "Entropy_") -> Path:
        """
        Default on-disk location for the cached sensitivity trajectories.

        The filename carries every cfg field that changes what gets loaded, so
        a bias-corrected pipeline or a different response threshold writes its
        own cache instead of silently reusing the wrong one. (data_dir already
        separates the bias-corrected runs.)
        """
        return Path(self.cfg.results_dir) / (
            f"_sens_trajectories_{prefix.rstrip('_')}"
            f"_min{self.cfg.n_responses_threshold}"
            f"_per{self.cfg.n_responses_per_iter}.npz"
        )

    @staticmethod
    def _pack_trajectories(trajectories) -> Dict[str, np.ndarray]:
        """Ragged (id, x, y) triples -> flat arrays that npz can hold."""
        if not trajectories:
            empty = np.array([], dtype=np.int64)
            return {"ids": empty, "lengths": empty,
                    "x": np.array([]), "y": np.array([])}
        return {
            "ids": np.array([t[0] for t in trajectories], dtype=np.int64),
            "lengths": np.array([len(t[1]) for t in trajectories], dtype=np.int64),
            "x": np.concatenate([t[1] for t in trajectories]),
            "y": np.concatenate([t[2] for t in trajectories]),
        }

    @staticmethod
    def _unpack_trajectories(
        ids: np.ndarray, lengths: np.ndarray, x: np.ndarray, y: np.ndarray
    ) -> List[Tuple[int, np.ndarray, np.ndarray]]:
        """Inverse of _pack_trajectories."""
        trajectories, start = [], 0
        for sid, n in zip(ids, lengths):
            stop = start + int(n)
            trajectories.append((int(sid), x[start:stop], y[start:stop]))
            start = stop
        return trajectories

    def load_sensitivity_trajectories(
        self,
        sentence_ids=None,
        prefix: str = "Entropy_",
        use_cache: bool = True,
        cache_path: Optional[Union[str, Path]] = None,
        save_cache: bool = True,
    ) -> List[Tuple[int, np.ndarray, np.ndarray]]:
        """
        Load and aggregate the per-sentence entropy trajectories used by the
        sensitivity grid search, keeping only sentences that meet
        cfg.n_responses_threshold.

        Reading every sentence file is the slow step in the grid search and in
        the trajectory panels, so the result is cached twice: on the instance,
        and as a single .npz next to the results. The disk cache survives a
        kernel restart, so the panels only pay the read cost once.

        Parameters
        ----------
        sentence_ids : iterable, optional
            Sentence IDs to process (e.g. from get_all_ids()). Only needed when
            neither cache can serve the request.
        prefix : str
            Column prefix that identifies entropy columns (default "Entropy_").
        use_cache : bool
            Reuse the in-memory or on-disk cache if either is available
            (default True). Pass False to force a re-read from the sentence
            files, which also refreshes the disk cache.
        cache_path : str or Path, optional
            Override the .npz location. Defaults to _sens_cache_path(prefix).
        save_cache : bool
            Write the .npz after a re-read (default True).

        Returns
        -------
        list of (int, np.ndarray, np.ndarray)
            One (sentence_id, iterations, mean_entropy) triple per kept sentence.
        """
        if use_cache and getattr(self, "_sens_trajectories", None) is not None:
            return self._sens_trajectories

        path = (
            Path(cache_path) if cache_path is not None
            else self._sens_cache_path(prefix)
        )

        if use_cache and path.exists():
            with np.load(path) as npz:
                trajectories = self._unpack_trajectories(
                    npz["ids"], npz["lengths"], npz["x"], npz["y"]
                )
            self._sens_trajectories = trajectories
            print(f"Loaded {len(trajectories)} cached trajectories from {path.name}")
            return trajectories

        if sentence_ids is None:
            raise RuntimeError(
                f"No cached trajectories at {path} — pass sentence_ids "
                "(e.g. get_all_ids()) to build the cache."
            )

        threshold = self.cfg.n_responses_threshold
        trajectories = []

        for sid in sentence_ids:
            df = self.load_sentence_entropy(sid)
            entropy_cols = [c for c in df.columns if c.startswith(prefix)]
            if len(entropy_cols) * self.cfg.n_responses_per_iter < threshold:
                continue
            agg = self.get_aggregated_stats(df).sort_values("Iteration")
            trajectories.append(
                (int(sid), agg["Iteration"].to_numpy(), agg["mean_entropy"].to_numpy())
            )

        self._sens_trajectories = trajectories

        if save_cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **self._pack_trajectories(trajectories))
            print(f"Cached {len(trajectories)} trajectories to {path.name}")

        return trajectories

    @staticmethod
    def _convergence_iteration(
        x: np.ndarray,
        y: np.ndarray,
        window: int,
        slope_thresh: float,
        consecutive: int,
    ) -> Optional[int]:
        """Windowed-slope convergence iteration for one trajectory, or None."""
        if window >= len(y):
            return None

        slope = np.full_like(y, np.nan, dtype=float)
        slope[window:] = (y[window:] - y[:-window]) / window
        small = np.abs(slope) < slope_thresh

        run = 0
        for i in range(len(x)):
            if not np.isfinite(slope[i]):
                continue
            run = run + 1 if small[i] else 0
            if run >= consecutive:
                return int(x[i - consecutive + 1])
        return None

    def run_sensitivity_analysis_streaming(
            self,
            sentence_ids,
            windows: Tuple[int, ...] = (3, 5, 7),
            slopes: Tuple[float, ...] = (0.001, 0.005, 0.01),
            consecutives: Tuple[int, ...] = (2, 3, 4, 5),
            quantiles: Tuple[float, ...] = (0.5, 0.8, 0.9),
            prefix: str = "Entropy_",
            output_path: Optional[Path] = None,
            append: bool = True,
            reload: bool = False,
    ) -> pd.DataFrame:
        """
        Grid search over convergence hyperparameters to assess robustness.

        Only grid cells that are not already in `output_path` are computed, so
        new windows/slopes/consecutives can be added to an existing sensitivity
        table without redoing the whole grid.

        Parameters
        ----------
        sentence_ids : iterable
            Sentence IDs to process (e.g. from get_all_ids()).
        windows, slopes, consecutives, quantiles
            Grid values to cover. Cells already present in the saved table are
            skipped, not recomputed.
        prefix : str
            Column prefix that identifies entropy columns (default "Entropy_").
        output_path : Path, optional
            CSV to read existing results from and write the merged table to.
        append : bool
            Reuse the rows already stored in `output_path` (default True).
            Pass False to recompute the full grid from scratch.
        reload : bool
            Force re-reading the sentence files instead of using the cached
            trajectories from a previous call (default False).

        Returns
        -------
        pd.DataFrame  — same schema as run_sensitivity_analysis, sorted by
        window, slope_thresh, consecutive.
        """
        sort_cols = ["window", "slope_thresh", "consecutive"]

        existing = pd.DataFrame()
        if append and output_path is not None and Path(output_path).exists():
            existing = pd.read_csv(output_path)

        done = set()
        if not existing.empty:
            done = {
                self._grid_key(w, s, c)
                for w, s, c in zip(
                    existing["window"], existing["slope_thresh"], existing["consecutive"]
                )
            }

        todo = [
            combo for combo in product(windows, slopes, consecutives)
            if self._grid_key(*combo) not in done
        ]

        if not todo:
            print(f"Grid already complete ({len(existing)} rows) — nothing to compute.")
            return existing.sort_values(sort_cols).reset_index(drop=True)

        print(f"Computing {len(todo)} new grid cell(s); reusing {len(done)} existing.")

        trajectories = self.load_sensitivity_trajectories(
            sentence_ids, prefix=prefix, use_cache=not reload
        )
        if not trajectories:
            return existing

        n_total = len(trajectories)

        records = []
        for window, slope_thresh, consecutive in todo:
            responses_to_converge = []
            for _sid, x, y in trajectories:
                conv_iter = self._convergence_iteration(
                    x, y, window, slope_thresh, consecutive
                )
                if conv_iter is not None:
                    responses_to_converge.append(conv_iter * self.cfg.n_responses_per_iter)

            n_conv = len(responses_to_converge)
            pct_conv = 100.0 * n_conv / n_total if n_total > 0 else 0.0

            row = {
                "window": window,
                "slope_thresh": slope_thresh,
                "consecutive": consecutive,
                "pct_converged": round(pct_conv, 1),
            }
            for q in quantiles:
                key = f"q{int(q * 100)}_responses"
                row[key] = round(float(np.quantile(responses_to_converge, q)), 1) if responses_to_converge else np.nan
            records.append(row)

        new_rows = pd.DataFrame(records)

        if not existing.empty:
            missing_cols = set(new_rows.columns) ^ set(existing.columns)
            if missing_cols:
                print(f"Warning: column mismatch with saved table ({sorted(missing_cols)}).")
            sensitivity_df = pd.concat([existing, new_rows], ignore_index=True)
        else:
            sensitivity_df = new_rows

        sensitivity_df = sensitivity_df.sort_values(sort_cols).reset_index(drop=True)

        if output_path is not None:
            sensitivity_df.to_csv(output_path, index=False)
            print(
                f"Sensitivity analysis saved to {output_path} "
                f"({len(new_rows)} new rows, {len(sensitivity_df)} total)"
            )
        return sensitivity_df

    # =========================================================================
    # Plotting Methods
    # =========================================================================
    def plot_sensitivity_heatmap(
        self,
        sensitivity_df: pd.DataFrame,
        metric: str = "q90_responses",
        consecutive_val: int = 3,
        ax: Optional[Axes] = None,
        fontsize: int = 14,
        title: Optional[str] = None
    ) -> Axes:

        subset = sensitivity_df[sensitivity_df["consecutive"] == consecutive_val].copy()
        pivot = subset.pivot(index="window", columns="slope_thresh", values=metric)

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4))

        sns.heatmap(
            pivot,
            annot=True,
            fmt=".1f",
            cmap="YlOrRd",
            ax=ax,
            linewidths=0.5,
            cbar_kws={"label": metric}
        )
        ax.set_xlabel("Slope threshold (bits/response)", fontsize=fontsize)
        ax.set_ylabel("Window size (steps)", fontsize=fontsize)
        ax.tick_params(labelsize=fontsize - 2)
        if title:
            ax.set_title(title, fontsize=fontsize + 1)
        else:
            ax.set_title(
                f"{metric} — consecutive={consecutive_val}",
                fontsize=fontsize + 1
            )

        return ax

    def plot_global_with_stability(
        self,
        color: str,
        fontsize: int = 20,
        ax: Optional[Axes] = None,
        show_quantiles: bool = True,
        quantiles: Tuple[float, ...] = (0.5, 0.8, 0.9),
        xlim: Optional[Tuple[float, float]] = None
    ) -> Axes:
        """
        Plot entropy trajectories colored by convergence status.

        Creates a line plot showing entropy evolution for each sentence,
        with converged sentences in the specified color and non-converged
        sentences in gray. Optionally displays convergence quantile lines.

        Pass xlim to crop the axis where a few long sentences stretch it (the
        French study runs to 451 responses); set it here rather than calling
        ax.set_xlim() afterwards, so the quantile labels are spaced against the
        axis that is actually shown.
        """
        if ax is None:
            ax = plt.gca()
        
        mean_sent = self.mean_sentence.copy()
        convs = self.convs
        mean_sent["num_resp"] = mean_sent["Iteration"] * self.cfg.n_responses_per_iter
        
        # Map sentence IDs to stability status
        sentence_ids = mean_sent["Sentence_ID"].unique()
        stability_map = {
            sid: "Stable" if stab is not None else "Non-stable"
            for sid, stab in zip(sentence_ids, convs)
        }
        mean_sent["Stability"] = mean_sent["Sentence_ID"].map(stability_map)

        # Plot stable sentences
        stable = mean_sent[mean_sent["Stability"] == "Stable"]
        if not stable.empty:
            sns.lineplot(
                data=stable,
                x="num_resp",
                y="mean_entropy",
                units="Sentence_ID",
                estimator=None,
                lw=0.5,
                alpha=0.6,
                color=color,
                ax=ax
            )
        
        # Plot non-stable sentences
        non_stable = mean_sent[mean_sent["Stability"] == "Non-stable"]
        if not non_stable.empty:
            sns.lineplot(
                data=non_stable,
                x="num_resp",
                y="mean_entropy",
                units="Sentence_ID",
                estimator=None,
                lw=0.8,
                alpha=0.8,
                color=self.cfg.color_palette['non_converged'],
                ax=ax
            )

        # Crop before placing quantile labels, so their spacing is measured
        # against the visible axis
        if xlim is not None:
            ax.set_xlim(*xlim)

        # Add quantile lines
        if show_quantiles and hasattr(self, 'conv_quantiles'):
            # The labels are rotated 90 degrees, so their extent along x is one
            # line height. Where the axis is wide relative to the quantile
            # spread (French: 55/77/90 responses on an axis running to 451)
            # neighbouring labels would overprint, so crowded ones step down
            # instead. Well-separated labels stay flush with the top.
            label_fs = fontsize - 6
            axes_width_pts = ax.get_position().width * ax.figure.get_size_inches()[0] * 72
            x_span = ax.get_xlim()[1] - ax.get_xlim()[0]
            pts_per_unit = axes_width_pts / x_span if x_span > 0 else 0.0
            min_gap_pts = label_fs * 1.45   # line height + bbox padding
            step_pts = label_fs * 2.4       # vertical drop per stagger level
            y_top = ax.get_ylim()[1]

            placed: List[Tuple[float, int]] = []
            present = [(q, self.conv_quantiles[q]) for q in quantiles if q in self.conv_quantiles]

            for q, x_q in sorted(present, key=lambda item: item[1]):
                ax.axvline(
                    x_q,
                    linestyle="--",
                    linewidth=2,
                    color='black',
                    alpha=0.7
                )

                # Drop below any already-placed label that is too close in x
                level = 0
                for x_prev, level_prev in placed:
                    if abs(x_q - x_prev) * pts_per_unit < min_gap_pts and level_prev >= level:
                        level = level_prev + 1
                placed.append((x_q, level))

                ax.annotate(
                    f"{int(q * 100)}%",
                    xy=(x_q, y_top),
                    xycoords="data",
                    xytext=(0, -level * step_pts),
                    textcoords="offset points",
                    ha="right",
                    va="top",
                    fontsize=label_fs,
                    rotation=90,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1.5)
                )

        # Style the plot
        ax.set_xlabel("Number of responses", fontsize=fontsize)
        ax.set_ylabel("Mean entropy", fontsize=fontsize)
        ax.tick_params(axis='both', labelsize=fontsize - 5)
        
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        
        sns.despine(ax=ax)
        ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.4)
        ax.set_axisbelow(True)

        return ax

    def plot_trajectories_at_slope(
        self,
        color: str,
        slope_thresh: float,
        sentence_ids=None,
        window: Optional[int] = None,
        consecutive: Optional[int] = None,
        ax: Optional[Axes] = None,
        fontsize: int = 20,
        prefix: str = "Entropy_",
        annotate: bool = True,
        title: Optional[str] = None,
    ) -> Axes:
        """
        Plot entropy trajectories at one slope threshold, greying out the
        sentences that fail to converge there.

        Tightening the threshold moves sentences from the coloured set into the
        grey set, so a row of these panels at decreasing slope values shows
        which sentences drop out, and where in the trajectory they sit.

        Parameters
        ----------
        color : str
            Colour for sentences that still converge at this threshold.
        slope_thresh : float
            Slope threshold for this panel.
        sentence_ids : iterable, optional
            Sentence IDs to process. Only needed before trajectories are cached.
        window, consecutive : int, optional
            Convergence parameters. Default to cfg.window / cfg.consecutive.
        ax : Axes, optional
            Target axes (default: current axes).
        annotate : bool
            Write the converged percentage into the panel (default True).
        title : str, optional
            Panel title. Defaults to the slope threshold.

        Returns
        -------
        Axes
        """
        if ax is None:
            ax = plt.gca()

        window = self.cfg.window if window is None else window
        consecutive = self.cfg.consecutive if consecutive is None else consecutive

        trajectories = self.load_sensitivity_trajectories(
            sentence_ids, prefix=prefix, use_cache=True
        )

        converged, dropped = [], []
        for _sid, x, y in trajectories:
            segment = np.column_stack([x * self.cfg.n_responses_per_iter, y])
            conv_iter = self._convergence_iteration(
                x, y, window, slope_thresh, consecutive
            )
            (converged if conv_iter is not None else dropped).append(segment)

        # Converged first, dropouts on top — the dropouts are the point of the panel
        if converged:
            ax.add_collection(LineCollection(
                converged, colors=color, linewidths=0.5, alpha=0.6
            ))
        if dropped:
            ax.add_collection(LineCollection(
                dropped,
                colors=self.cfg.color_palette['non_converged'],
                linewidths=0.8,
                alpha=0.8,
            ))

        ax.autoscale_view()
        ax.set_xlabel("Number of responses", fontsize=fontsize)
        ax.set_ylabel("Mean entropy", fontsize=fontsize)
        ax.set_title(
            f"slope < {slope_thresh:g}" if title is None else title,
            fontsize=fontsize,
        )
        ax.tick_params(axis='both', labelsize=fontsize - 5)

        if annotate:
            n_total = len(trajectories)
            pct = 100.0 * len(converged) / n_total if n_total else 0.0
            ax.text(
                0.97, 0.05,
                f"{pct:.1f}% converged\n{len(dropped)}/{n_total} grey",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=fontsize - 6,
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=2),
            )

        sns.despine(ax=ax)
        ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.4)
        ax.set_axisbelow(True)

        return ax

    def plot_convergence_vs_entropy(
        self,
        color: str,
        ax_scatter: Optional[Axes] = None,
        ax_xhist: Optional[Axes] = None,
        ax_yhist: Optional[Axes] = None,
        fontsize: int = 20
    ) -> None:
        """
        Plot scatter of convergence iteration vs. final entropy with marginal histograms.
        
        Creates a scatter plot showing the relationship between final entropy
        and the number of iterations needed for convergence, with optional
        marginal histograms.
        """
        results = self.results
        if ax_scatter is None:
            ax_scatter = plt.gca()

        filtered = results.dropna(subset=["Convergence_Iteration"])
        if filtered.empty:
            return

        # Scatter plot
        ax_scatter.scatter(
            filtered["Final_Entropy"],
            filtered["Convergence_Iteration"],
            alpha=0.7,
            color=color
        )
        ax_scatter.set_xlabel("Final Entropy", fontsize=fontsize)
        ax_scatter.set_ylabel("Convergence Iteration", fontsize=fontsize)
        ax_scatter.tick_params(axis="both", labelsize=fontsize - 5)

        # X marginal histogram
        if ax_xhist is not None:
            ax_xhist.hist(
                filtered["Final_Entropy"],
                bins=30,
                color=color,
                alpha=0.7
            )
            ax_xhist.axis("off")

        # Y marginal histogram
        if ax_yhist is not None:
            ax_yhist.hist(
                filtered["Convergence_Iteration"],
                bins=30,
                orientation="horizontal",
                color=color,
                alpha=0.7
            )
            ax_yhist.axis("off")


# =============================================================================
# Hyperparameter sensitivity: line + range plots (replacement for the heatmaps)
# =============================================================================

_SENS_PARAMS = {
    "slope_thresh": "Slope threshold",
    "window": "Window size",
    "consecutive": "Consecutive steps",
}

_SENS_METRIC_LABELS = {
    "pct_converged": "Sentences converged (%)",
    "q50_responses": "Response number to median convergence",
    "q80_responses": "Response number to 80th-pct convergence",
    "q90_responses": "Response number to 90th-pct convergence",
}

_SENS_EFFECT_LABELS = {
    "pct_converged": "Change in % converged (percentage points)",
    "q50_responses": "Change in median responses",
    "q80_responses": "Change in 80th-pct responses",
    "q90_responses": "Change in 90th-pct responses",
}


def sensitivity_parameter_effects(
    sensitivity_by_label: Dict[str, pd.DataFrame],
    metric: str = "q90_responses",
) -> pd.DataFrame:
    """
    Quantify how much each hyperparameter moves `metric` on its own.

    For every parameter, the other two are held fixed at each of their grid
    values and the parameter of interest is swept; the spread (max - min) of
    `metric` is recorded for each such slice. Returns the worst case and the
    typical case across all slices, which is what the text reports as
    "varying X changed the outcome by at most N".

    Parameters
    ----------
    sensitivity_by_label : dict
        Maps a display label (e.g. "German") to the grid table produced by
        `EntropyPipeline.run_sensitivity_analysis_streaming`.
    metric : str
        Column of the grid table to summarise.

    Returns
    -------
    pd.DataFrame
        Columns: label, parameter, max_range, median_range, n_slices.
    """
    ranges = sensitivity_parameter_ranges(sensitivity_by_label, metric)
    return (
        ranges.groupby(["label", "parameter"], sort=False)["range"]
        .agg(max_range="max", median_range="median", n_slices="size")
        .reset_index()
    )


def sensitivity_parameter_ranges(
    sensitivity_by_label: Dict[str, pd.DataFrame],
    metric: str = "q90_responses",
) -> pd.DataFrame:
    """
    Per-slice spread behind `sensitivity_parameter_effects`.

    One row per (dataset, parameter, slice): the range (max - min) of `metric`
    when that parameter alone is swept with the other two fixed at one
    combination of grid values. This is the distribution the boxplots in
    `plot_sensitivity_summary` show.

    Returns
    -------
    pd.DataFrame
        Columns: label, parameter, range.
    """
    rows = []
    for label, df in sensitivity_by_label.items():
        for param in _SENS_PARAMS:
            others = [p for p in _SENS_PARAMS if p != param]
            spread = df.groupby(others)[metric].agg(lambda s: s.max() - s.min())
            rows.extend(
                {"label": label, "parameter": _SENS_PARAMS[param], "range": float(v)}
                for v in spread
            )
    return pd.DataFrame(rows)


def _plot_sensitivity_trend(
    ax: Axes,
    sensitivity_by_label: Dict[str, pd.DataFrame],
    colors: Dict[str, str],
    metric: str,
    default_window: int,
    default_consecutive: int,
    markers: Tuple[str, ...],
    fontsize: int,
) -> None:
    """Lines over slope threshold; band = spread over window x consecutive."""
    for i, (label, df) in enumerate(sensitivity_by_label.items()):
        color = colors[label]
        slopes = np.sort(df["slope_thresh"].unique())

        # Every other grid setting, drawn faintly: the band is the data, not a
        # summary statistic laid over it.
        for (win, con), grp in df.groupby(["window", "consecutive"]):
            grp = grp.sort_values("slope_thresh")
            ax.plot(
                grp["slope_thresh"], grp[metric],
                color=color, alpha=0.30, linewidth=0.8, zorder=2,
            )

        bounds = df.groupby("slope_thresh")[metric].agg(["min", "max"]).loc[slopes]
        ax.fill_between(
            slopes, bounds["min"], bounds["max"],
            color=color, alpha=0.18, linewidth=0, zorder=1,
        )

        default = df[
            (df["window"] == default_window)
            & (df["consecutive"] == default_consecutive)
        ].sort_values("slope_thresh")
        ax.plot(
            default["slope_thresh"], default[metric],
            color=color, linewidth=2.0, zorder=4,
            marker=markers[i % len(markers)], markersize=7,
            markeredgecolor="white", markeredgewidth=1.2,
            label=label,
        )

    slopes_all = np.sort(
        np.unique(np.concatenate(
            [d["slope_thresh"].unique() for d in sensitivity_by_label.values()]
        ))
    )
    ax.set_xticks(slopes_all)
    ax.set_xticklabels([f"{s:g}" for s in slopes_all], rotation=45, ha="right")
    ax.set_xlabel("Slope threshold (bits/response)", fontsize=fontsize - 2)
    ax.set_ylabel(_SENS_METRIC_LABELS.get(metric, metric), fontsize=fontsize - 2)
    ax.tick_params(axis="both", labelsize=fontsize - 5)
    ax.margins(x=0.05)
    sns.despine(ax=ax)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)


def _plot_sensitivity_effects(
    ax: Axes,
    ranges: pd.DataFrame,
    colors: Dict[str, str],
    metric: str,
    fontsize: int,
) -> None:
    """
    Horizontal boxplots: the spread each parameter induces on its own, one box
    per dataset, over every slice of the other two parameters.

    The slices are few (9 for the slope threshold, 24 for the others), so the
    individual values are drawn on top of each box.
    """
    labels = list(colors)
    params = list(_SENS_PARAMS.values())
    n = len(labels)
    height = 0.8 / n
    rng = np.random.default_rng(0)  # fixed jitter, so reruns look identical

    for i, label in enumerate(labels):
        sub = ranges[ranges["label"] == label]
        data = [sub.loc[sub["parameter"] == p, "range"].to_numpy() for p in params]
        offset = (i - (n - 1) / 2) * height
        ypos = np.arange(len(params)) + offset
        color = colors[label]

        ax.boxplot(
            data, positions=ypos, vert=False, widths=height * 0.8,
            patch_artist=True, showfliers=False, zorder=2,
            boxprops=dict(facecolor=shade(color, 0.55), edgecolor=color, linewidth=1.2),
            medianprops=dict(color=shade(color, -0.4), linewidth=2),
            whiskerprops=dict(color=color, linewidth=1.2),
            capprops=dict(color=color, linewidth=1.2),
        )
        for y, vals in zip(ypos, data):
            jitter = rng.uniform(-height * 0.25, height * 0.25, size=len(vals))
            ax.scatter(
                vals, y + jitter, s=14, color=color, alpha=0.8,
                linewidths=0, zorder=3,
            )

    ax.set_yticks(np.arange(len(params)))
    ax.set_yticklabels(params, fontsize=fontsize - 4)
    ax.invert_yaxis()  # slope threshold on top
    ax.set_xlabel(_SENS_EFFECT_LABELS.get(metric, metric), fontsize=fontsize - 2)
    ax.tick_params(axis="x", labelsize=fontsize - 5)
    ax.set_xlim(left=0)
    ax.margins(x=0.05)
    sns.despine(ax=ax)
    ax.grid(True, axis="x", linestyle="--", linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)


def _plot_trajectory_block(
    fig,
    subplot_spec,
    pipelines: Dict[str, "EntropyPipeline"],
    colors: Dict[str, str],
    slopes: Tuple[float, ...],
    window: int,
    consecutive: int,
    fontsize: int,
    annotate: bool,
    tick_labelsize: float,
) -> np.ndarray:
    """
    One row of trajectory panels per dataset, one column per slope threshold.

    Window and consecutive are held fixed so the only thing changing across a
    row is the slope threshold: sentences move from the coloured set into the
    grey set as it tightens, which is the same story the trend panels tell in
    aggregate, shown sentence by sentence.
    """
    labels = list(pipelines)
    gs = subplot_spec.subgridspec(len(labels), len(slopes))
    axes = np.empty((len(labels), len(slopes)), dtype=object)

    for row, label in enumerate(labels):
        pipe = pipelines[label]
        # IDs are only needed to build the trajectory cache; skip reading
        # all_info.csv when the trajectories are already loaded.
        ids = None if getattr(pipe, "_sens_trajectories", None) is not None else pipe.get_all_ids()
        for col, slope in enumerate(slopes):
            # Share scales within a row so the panels are visually comparable;
            # across rows the entropy ranges differ per dataset.
            share = {} if col == 0 else {
                "sharex": axes[row, 0], "sharey": axes[row, 0]
            }
            ax = fig.add_subplot(gs[row, col], **share)
            axes[row, col] = ax

            pipe.plot_trajectories_at_slope(
                color=colors[label],
                slope_thresh=slope,
                sentence_ids=ids,
                window=window,
                consecutive=consecutive,
                ax=ax,
                fontsize=fontsize,
                annotate=annotate,
            )
            # Labels only on the outer edges of the block.
            ax.set_title(
                f"slope < {slope:g}" if row == 0 else "", fontsize=fontsize
            )
            ax.set_xlabel(
                "Number of responses" if row == len(labels) - 1 else "",
                fontsize=fontsize,
            )
            ax.set_ylabel(
                f"{label}\nMean entropy" if col == 0 else "", fontsize=fontsize
            )
            # plot_trajectories_at_slope sizes its ticks off its own fontsize;
            # override so panel E's ticks match those in A-D.
            ax.tick_params(axis="both", labelsize=tick_labelsize)
            if col > 0:
                ax.tick_params(labelleft=False)

    return axes


def plot_sensitivity_summary(
    sensitivity_by_label: Dict[str, pd.DataFrame],
    colors: Dict[str, str],
    metrics: Tuple[str, str] = ("pct_converged", "q90_responses"),
    default_window: int = 5,
    default_consecutive: int = 3,
    markers: Tuple[str, ...] = ("o", "s", "^", "D"),
    fontsize: int = 16,
    figsize: Optional[Tuple[float, float]] = None,
    suptitle: Optional[str] = None,
    pipelines: Optional[Dict[str, "EntropyPipeline"]] = None,
    trajectory_slopes: Tuple[float, ...] = (0.002, 0.003, 0.005, 0.007),
    trajectory_fontsize: Optional[int] = None,
    annotate_trajectories: bool = False,
    show_legend: bool = True,
    summary_ratios: Tuple[float, float] = (1.0, 2.1),
    summary_height: float = 9.5,
    traj_row_height: float = 3.4,
    width: float = 13.0,
    gap_ab: float = 0.35,
    gap_to_e: float = 0.9,
    hspace: float = 0.0,
    wspace: float = 0.05,
):
    """
    Supplementary sensitivity figure, replacing the window x slope heatmaps.

    Panels A / C: the largest change each parameter produces when it alone is
    swept, with the other two held at every grid value in turn.

    Panels B / D: each metric against the slope threshold. The heavy line is
    the default criterion; the faint lines and the band behind it are every
    other window x consecutive combination, so the reader sees directly that
    the slope threshold sets the outcome and the other two barely move it.

    Panel E (only when `pipelines` is given): the per-sentence trajectories at
    a few slope thresholds, greying out the sentences that fail to converge -
    the same story as B, sentence by sentence rather than in aggregate.

    Parameters
    ----------
    sensitivity_by_label : dict
        Maps a display label (e.g. "German") to that dataset's grid table.
    colors : dict
        Maps the same labels to hex colours.
    metrics : tuple of str
        The two grid-table columns shown in the left and right columns. Pass a
        single metric to get one row instead: its effects panel (A) and trend
        panel (B) side by side, with the trajectories below as panel C. In that
        layout summary_ratios and gap_ab set widths rather than heights.
    pipelines : dict, optional
        Maps the same labels to their EntropyPipeline. Supplying this adds
        panel E; omitting it returns the A-D figure alone.
    trajectory_slopes : tuple of float
        Slope thresholds for the panel E columns, in the order given
        (default: strictest to loosest, matching the x axis of B and D).
    trajectory_fontsize : int, optional
        Font size inside panel E (default: fontsize - 2). Tick labels ignore
        it and match A-D instead, so the two blocks read as one figure.
    annotate_trajectories : bool
        Draw the per-panel "% converged" box in panel E (default False - the
        same numbers are already the curve in panel B).
    show_legend : bool
        Draw the dataset legend on panel B (default True).
    summary_ratios : (float, float)
        Height ratio of the effects row (A/C) to the trend row (B/D) within the
        summary block (default (1.0, 2.1) - the trend panels are the taller).
    summary_height, traj_row_height : float
        Heights in inches of the A-D block and of one row of panel E (defaults
        9.5 and 3.4). Their ratio is what sets how much of the figure each
        block gets; both are ignored if you pass `figsize` yourself.
    width : float
        Figure width in inches (default 13), ignored if `figsize` is given.
    gap_ab : float
        Height of the spacer row between the A/C row and the B/D row, in the
        same units as `summary_ratios` (default 0.35). The figure grows to
        absorb it, so the panels keep their size.
    gap_to_e : float
        Height in inches of the spacer row between the A-D block and panel E
        (default 0.9). Ignored when `pipelines` is not supplied.
    hspace, wspace : float
        Layout-engine spacing, as a fraction of a panel's size, on top of what
        the decorations need (defaults 0.0 / 0.05). The engine applies these at
        every nesting level, so hspace is what sets the gap between E's two
        rows - use gap_ab and gap_to_e for the other two gaps.

    Returns
    -------
    (Figure, dict)
        The dict holds "effects", "trends" and "trajectories" (None when
        `pipelines` was not supplied), each an ndarray of Axes.
    """
    n_metrics = len(metrics)
    show_traj = pipelines is not None
    traj_rows = len(pipelines) if show_traj else 0
    # A single metric puts its effects and trend panels side by side in one
    # row; summary_ratios and gap_ab then act on widths instead of heights.
    side_by_side = n_metrics == 1

    # Empty spacer rows, not engine hspace: the engine applies one gap at every
    # nesting level, so raising it would also push apart the rows inside panel
    # E - those are one plot and belong together. A spacer row widens exactly
    # one gap. The summary block grows by its spacer so the panels in it keep
    # their size rather than being squeezed by the gap.
    r_effects, r_trend = summary_ratios
    if side_by_side:
        summary_h = summary_height / 2
    else:
        summary_h = (
            summary_height * (r_effects + gap_ab + r_trend) / (r_effects + r_trend)
        )
    traj_h = traj_row_height * traj_rows

    if figsize is None:
        figsize = (width, summary_h + (gap_to_e + traj_h if show_traj else 0.0))

    # constrained_layout, not tight_layout: it is the one that handles nested
    # gridspecs, the rotated tick labels and the shared-axis block correctly.
    fig = plt.figure(figsize=figsize, constrained_layout=True)

    # The engine's own spacing stays near zero - it is the part that cannot be
    # targeted at a single gap. It still sets the gap between E's rows.
    engine = fig.get_layout_engine()
    if hasattr(engine, "set"):
        engine.set(hspace=hspace, wspace=wspace)
    elif hasattr(fig, "set_constrained_layout_pads"):  # matplotlib < 3.6
        fig.set_constrained_layout_pads(hspace=hspace, wspace=wspace)

    if show_traj:
        outer = fig.add_gridspec(
            3, 1, height_ratios=[summary_h, gap_to_e, traj_h]
        )
        summary_parent = outer[0].subgridspec
        traj_spec = outer[2]
    else:
        summary_parent = fig.add_gridspec
        traj_spec = None

    if side_by_side:
        # One row: effects | spacer column | trend.
        top_gs = summary_parent(1, 3, width_ratios=[r_effects, gap_ab, r_trend])
        effect_specs, trend_specs = [top_gs[0, 0]], [top_gs[0, 2]]
    else:
        top_gs = summary_parent(
            3, n_metrics, height_ratios=[r_effects, gap_ab, r_trend]
        )
        # Row 1 is the spacer.
        effect_specs = [top_gs[0, col] for col in range(n_metrics)]
        trend_specs = [top_gs[2, col] for col in range(n_metrics)]

    axes = np.empty((2, n_metrics), dtype=object)
    for col, metric in enumerate(metrics):
        axes[0, col] = fig.add_subplot(effect_specs[col])
        axes[1, col] = fig.add_subplot(trend_specs[col])

        _plot_sensitivity_effects(
            axes[0, col],
            sensitivity_parameter_ranges(sensitivity_by_label, metric),
            colors, metric, fontsize,
        )
        _plot_sensitivity_trend(
            axes[1, col], sensitivity_by_label, colors, metric,
            default_window, default_consecutive, markers, fontsize,
        )

    if show_legend:
        # One legend for the figure, on the trend panel: dataset identity only.
        # The band and the heavy line are explained in the caption.
        handles, labels = axes[1, 0].get_legend_handles_labels()
        axes[1, 0].legend(
            handles, labels, fontsize=fontsize - 5, frameon=False,
            loc="lower right", handlelength=1.8, labelspacing=0.6,
        )

    for ax, letter in zip(axes.ravel(order="F"), "ABCD"):
        ax.set_title(
            letter, loc="left", fontsize=fontsize + 2,
            fontweight="bold", pad=8,
        )

    traj_axes = None
    if show_traj:
        traj_axes = _plot_trajectory_block(
            fig, traj_spec, pipelines, colors, trajectory_slopes,
            default_window, default_consecutive,
            fontsize - 2 if trajectory_fontsize is None else trajectory_fontsize,
            annotate_trajectories,
            fontsize - 5,  # same tick size as the A-D panels
        )
        # loc="left" is a separate Text from the centred "slope < x" title,
        # so the block letter and the column heading coexist.
        # Next letter after the summary panels: E with two metrics, C with one.
        traj_axes[0, 0].set_title(
            chr(ord("A") + axes.size), loc="left",
            fontsize=fontsize + 2, fontweight="bold", pad=8,
        )

    if suptitle:
        fig.suptitle(suptitle, fontsize=fontsize + 3)

    return fig, {
        "effects": axes[0], "trends": axes[1], "trajectories": traj_axes,
    }


# =============================================================================
# Plug-in vs Miller-Madow bias correction
# =============================================================================

def shade(color, amount: float):
    """Lighten (amount > 0) or darken (amount < 0) a colour, keeping its hue."""
    rgb = mcolors.to_rgb(color)
    if amount >= 0:
        return tuple(c + (1.0 - c) * amount for c in rgb)
    return tuple(c * (1.0 + amount) for c in rgb)


def _mean_sd_trajectory(
    pipe: "EntropyPipeline", sentence_id: int, prefix: str = "Entropy_"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-iteration mean and SD across bootstrap rounds for one sentence."""
    df = pipe.load_sentence_entropy(sentence_id)
    ent_cols = [c for c in df.columns if c.startswith(prefix)]
    iters = np.array([int(c.replace(prefix, "")) for c in ent_cols])
    return iters, df[ent_cols].mean().to_numpy(), df[ent_cols].std().to_numpy()


def _sentence_text(pipe: "EntropyPipeline", sentence_id: int) -> str:
    """Sentence string for a numeric ID, with all_info.csv cached per pipeline."""
    all_info = getattr(pipe, "_all_info_cache", None)
    if all_info is None:
        all_info = pd.read_csv(pipe.cfg.data_dir / "all_info.csv")
        pipe._all_info_cache = all_info
    row = all_info[all_info["sentence_id"] == sentence_id]
    return row["sentence"].iloc[0] if len(row) else str(sentence_id)


def _plot_bc_scatter(
    ax: Axes,
    pipe_plugin: "EntropyPipeline",
    pipe_bc: "EntropyPipeline",
    label: str,
    color: str,
    fontsize: int,
) -> Tuple[float, int]:
    """Convergence iteration under each estimator, with identity line and fit."""
    conv_p = pipe_plugin.results.set_index("Sentence_ID")["Convergence_Iteration"]
    conv_bc = pipe_bc.results.set_index("Sentence_ID")["Convergence_Iteration"]
    merged = pd.concat(
        [conv_p, conv_bc], axis=1, keys=["plugin", "bc"]
    ).dropna()

    r, _ = pearsonr(merged["plugin"], merged["bc"])

    ax.scatter(
        merged["plugin"], merged["bc"],
        alpha=0.5, color=color, s=20,
        edgecolor="white", linewidths=0.3, zorder=2,
    )

    lim = max(merged["plugin"].max(), merged["bc"].max())
    ax.plot([0, lim], [0, lim], "k--", linewidth=1, zorder=3, label="identity")

    # Least-squares fit, darkened so it stays visible on top of its own points.
    slope, intercept = np.polyfit(merged["plugin"], merged["bc"], 1)
    xs = np.array([merged["plugin"].min(), merged["plugin"].max()])
    ax.plot(
        xs, slope * xs + intercept,
        color=shade(color, -0.4), linewidth=2, zorder=4,
        label="least-squares fit",
    )

    ax.set_xlabel("Plug-in convergence iteration", fontsize=fontsize)
    ax.set_ylabel("Miller-Madow convergence iteration", fontsize=fontsize)
    ax.set_title(
        f"{label}", fontsize=fontsize + 1 # (n={len(merged)} converged in both)
    )
    ax.text(
        0.05, 0.95, f"r = {r:.4f}",
        transform=ax.transAxes, fontsize=fontsize - 1, va="top",
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
    )
    # ax.legend(fontsize=fontsize - 3, frameon=False, loc="lower right")
    ax.tick_params(axis="both", labelsize=fontsize - 3)
    sns.despine(ax=ax)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)

    print(f"{label}: {len(merged)} sentences converged in both estimators, r={r:.4f}")

    return float(r), int(len(merged))


def _plot_bc_trajectories(
    ax: Axes,
    entries: List[Tuple[str, int, "EntropyPipeline", "EntropyPipeline", object]],
    fontsize: int,
    max_chars: int,
) -> List[Line2D]:
    """
    Example sentences under both estimators, +/- 1 SD across bootstrap rounds.

    Returns the legend handles rather than drawing the legend; the caller
    attaches it to the figure. An axes legend anchored outside its own axes
    makes constrained_layout reserve horizontal room on the shared gridspec
    columns, which squeezes the top row whenever figsize shrinks.
    """
    handles = []

    for label, sid, pipe_p, pipe_bc, color in entries:
        iters, m_p, s_p = _mean_sd_trajectory(pipe_p, sid)
        _, m_bc, s_bc = _mean_sd_trajectory(pipe_bc, sid)

        text = _sentence_text(pipe_p, sid)
        short = text[:max_chars] + "..." if len(text) > max_chars else text

        ax.plot(iters, m_p, color=color, lw=1.8, linestyle="-", zorder=3)
        ax.fill_between(
            iters, m_p - s_p, m_p + s_p, color=color, alpha=0.10, linewidth=0
        )
        ax.plot(iters, m_bc, color=color, lw=1.8, linestyle="--", zorder=3)
        ax.fill_between(
            iters, m_bc - s_bc, m_bc + s_bc, color=color, alpha=0.10, linewidth=0
        )

        handles.append(Line2D(
            [], [], color=color, lw=2.5, label=f'{label} #{sid}: "{short}"'
        ))

    # Colour identifies the sentence, line style the estimator. Splitting the
    # legend that way costs six entries instead of eight that repeat every
    # sentence name twice.
    # handles += [
    #     Line2D([], [], color="0.35", lw=1.8, linestyle="-", label="plug-in"),
    #     Line2D([], [], color="0.35", lw=1.8, linestyle="--", label="Miller-Madow"),
    # ]

    ax.set_xlabel("Number of responses", fontsize=fontsize)
    ax.set_ylabel("Mean entropy", fontsize=fontsize)
    ax.tick_params(axis="both", labelsize=fontsize - 3)
    sns.despine(ax=ax)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)

    return handles


def plot_bias_correction_figure(
    pairs: List[Tuple[str, "EntropyPipeline", "EntropyPipeline", str]],
    n_examples: int = 2,
    seed: int = 42,
    fontsize: int = 13,
    figsize: Optional[Tuple[float, float]] = None,
    height_ratios: Tuple[float, float] = (1.0, 0.85),
    max_sentence_chars: int = 40,
    example_ids: Optional[Dict[str, List[int]]] = None,
    legend_ncol: int = 2,
):
    """
    Plug-in vs Miller-Madow bias correction, as one figure.

    Top row: one scatter per dataset (panels A, B, ...) of convergence
    iteration under each estimator, with the identity line, the least-squares
    fit, and Pearson r.

    Bottom row: example sentence trajectories under both estimators, drawn
    across the full width. Colour identifies the sentence, line style the
    estimator, and the band is +/- 1 SD across bootstrap rounds.

    Parameters
    ----------
    pairs : list of (str, EntropyPipeline, EntropyPipeline, str)
        One (label, plug-in pipeline, bias-corrected pipeline, colour) per
        dataset. Both pipelines need analyse_category_streaming() to have run.
    n_examples : int
        Example sentences per dataset in the bottom panel (default 2). Within
        a dataset they share the hue and differ only in lightness.
    seed : int
        Seed for sampling the example sentences (default 42).
    example_ids : dict, optional
        Maps a label to explicit sentence IDs, bypassing the random draw.
    figsize : tuple, optional
        Defaults to (6 * number of datasets, 10), so adding a third dataset
        widens the figure instead of squashing the existing panels.
    legend_ncol : int
        Columns in the legend below the bottom panel (default 2). Long
        sentence labels are what make that legend wide - lower
        max_sentence_chars, or raise legend_ncol, if it overruns the figure.

    Returns
    -------
    (Figure, dict)
        The dict holds "scatters", "trajectories" and "stats" - the last a
        DataFrame of label / r / n, for quoting in the text.
    """
    rng = np.random.default_rng(seed)

    if figsize is None:
        figsize = (6.0 * len(pairs), 10.0)

    fig = plt.figure(figsize=figsize, constrained_layout=True)
    gs = fig.add_gridspec(2, len(pairs), height_ratios=list(height_ratios))

    scatter_axes, stats = [], []
    for col, (label, pipe_p, pipe_bc, color) in enumerate(pairs):
        ax = fig.add_subplot(gs[0, col])
        r, n = _plot_bc_scatter(ax, pipe_p, pipe_bc, label, color, fontsize)
        scatter_axes.append(ax)
        stats.append({"label": label, "r": r, "n": n})

    entries = []
    for label, pipe_p, pipe_bc, color in pairs:
        if example_ids is not None and label in example_ids:
            sids = [int(s) for s in example_ids[label]]
        else:
            pool = pipe_p.results["Sentence_ID"].dropna().to_numpy()
            sids = [
                int(s) for s in
                rng.choice(pool, size=n_examples, replace=False)
            ]
        # Spread the sentences of one dataset across lightness, not hue, so the
        # dataset stays identifiable at a glance.
        amounts = (
            np.linspace(-0.30, 0.35, len(sids)) if len(sids) > 1 else [0.0]
        )
        for sid, amount in zip(sids, amounts):
            entries.append((label, sid, pipe_p, pipe_bc, shade(color, amount)))

    ax_traj = fig.add_subplot(gs[1, :])
    handles = _plot_bc_trajectories(
        ax_traj, entries, fontsize, max_sentence_chars
    )

    # A figure legend, not an axes legend. An axes legend anchored below its
    # own axes forces constrained_layout to pad the shared gridspec columns,
    # so shrinking figsize narrowed the scatters instead of the legend.
    try:
        fig.legend(
            handles=handles, loc="outside lower center",
            ncol=legend_ncol, fontsize=fontsize - 2, frameon=False,
        )
    except ValueError:  # matplotlib < 3.6 has no "outside" legend locations
        leg = fig.legend(
            handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02),
            ncol=legend_ncol, fontsize=fontsize - 2, frameon=False,
        )
        leg.set_in_layout(False)

    for ax, letter in zip(scatter_axes + [ax_traj], "ABCDEFGH"):
        ax.set_title(
            letter, loc="left", fontsize=fontsize + 3,
            fontweight="bold", pad=8,
        )

    return fig, {
        "scatters": scatter_axes,
        "trajectories": ax_traj,
        "stats": pd.DataFrame(stats),
    }