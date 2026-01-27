from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np
import os
import pandas as pd
import seaborn as sns
from scipy.stats import entropy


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
        slope_thresh: float = 0.001,
        n_responses_threshold: int = 100
    ):
        self.data_dir = data_dir
        self.results_dir = results_dir or data_dir
        self.bootstrap_prefix = bootstrap_prefix
        self.info_suffix = info_suffix
        self.n_responses_per_iter = n_responses_per_iter
        self.slope_thresh = slope_thresh
        self.consecutive = consecutive
        self.n_responses_threshold = n_responses_threshold

        self.color_palette = {
            'english': '#029E73',      # Teal/cyan
            'german': '#CC78BC',       # Muted purple
            'non_converged': '#4A4A4A' # Dark gray
        }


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
            
            # Generate random permutations for all rounds at once
            # Shape: (rounds, n_total)
            rand_noise = np.random.rand(rounds, n_total)
            shuffle_indices = np.argsort(rand_noise, axis=1)
            
            # Apply shuffle to encoded responses
            # Shape: (rounds, n_total)
            shuffled_data = encoded_responses[shuffle_indices]
            
            # Convert to one-hot encoding for cumulative sum
            # Shape: (rounds, n_total, n_unique)
            eye = np.eye(n_unique)
            one_hot = eye[shuffled_data]
            
            # Cumulative counts along the response axis
            # Shape: (rounds, n_total, n_unique)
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
    
    Attributes
    ----------
    mean_sentence : pd.DataFrame
        Per-sentence aggregated entropy statistics.
    mean_total : pd.DataFrame
        Global entropy statistics across all sentences.
    results : pd.DataFrame
        Convergence analysis results per sentence.
    convs : list
        List of convergence iterations (None if not converged).
    kept_ids : list
        Sentence IDs that met the response threshold.
    conv_quantiles : dict
        Quantiles of responses needed for convergence.
    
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
        window: int = 5,
        consecutive: int = 3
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
        window : int
            Window size for slope calculation (default: 5).
        consecutive : int
            Number of consecutive low-slope iterations required (default: 3).
        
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
        slope[window:] = (y[window:] - y[:-window]) / window

        small = np.abs(slope) < slope_thresh

        # Find consecutive runs of small slopes
        run = 0
        for i in range(len(x)):
            if not np.isfinite(slope[i]):
                continue
            run = run + 1 if small[i] else 0
            if run >= consecutive:
                return int(x[i - consecutive + 1]), slope
        
        return None, slope

    def build_cat_dataframe(
        self,
        sentence_ids: np.ndarray,
        prefix: str = "Entropy_",
        verbose: bool = True
    ) -> pd.DataFrame:
        """
        Load and concatenate sentence data meeting the response threshold.
        
        Filters sentences based on the number of entropy columns (which
        corresponds to the number of responses).
        
        Parameters
        ----------
        sentence_ids : array-like
            Sentence IDs to attempt loading.
        prefix : str
            Prefix identifying entropy columns (default: "Entropy_").
        verbose : bool
            Whether to print loading progress (default: True).
        
        Returns
        -------
        pd.DataFrame
            Concatenated entropy data for all qualifying sentences.
        
        Sets self.kept_ids with the IDs of sentences that were included.
        """
        threshold = self.cfg.n_responses_threshold

        kept_dfs = []
        kept_ids = []
        skipped = []
        
        for sid in sentence_ids:
            df = self.load_sentence_entropy(sid)
            entropy_cols = [c for c in df.columns if c.startswith(prefix)]
            responses = len(entropy_cols) * self.cfg.n_responses_per_iter
            
            if responses >= threshold:
                kept_ids.append(sid)
                kept_dfs.append(df)
            else:
                skipped.append(sid)
        
        if verbose:
            print(f"Keeping {len(kept_dfs)} sentences, skipping {len(skipped)} sentences.")
            if skipped:
                print(f"Skipped sentence IDs: {skipped}")
        
        out = pd.concat(kept_dfs, ignore_index=True)
        self.kept_ids = kept_ids
        return out

    def analyse_category(
        self,
        cat_df: pd.DataFrame,
    ) -> Dict[str, pd.DataFrame]:
        """
        Computes aggregated statistics, detects convergence for each sentence,
        and summarizes the results.
        
        Parameters
        ----------
        cat_df : pd.DataFrame
            Concatenated entropy data from build_cat_dataframe().

        Returns
        -------
        dict
            Dictionary containing stats
            - mean_sentence: Per-sentence aggregated statistics
            - mean_total: Global statistics across sentences
            - stability_results: Convergence analysis results
        
        Sets instance attributes: mean_sentence, mean_total, results, convs.
        """
        self.mean_sentence = self.get_aggregated_stats(cat_df)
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
                "Convergence_Slope": slope
            })

        self.results = pd.DataFrame(results)

        # Report convergence statistics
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
            "stability_results": self.results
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

    # =========================================================================
    # Plotting Methods
    # =========================================================================
    
    def plot_global_with_stability(
        self,
        color: str,
        fontsize: int = 20,
        ax: Optional[Axes] = None,
        show_quantiles: bool = True,
        quantiles: Tuple[float, ...] = (0.5, 0.8, 0.9)
    ) -> Axes:
        """
        Plot entropy trajectories colored by convergence status.
        
        Creates a line plot showing entropy evolution for each sentence,
        with converged sentences in the specified color and non-converged
        sentences in gray. Optionally displays convergence quantile lines.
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

        # Add quantile lines
        if show_quantiles and hasattr(self, 'conv_quantiles'):
            for q in quantiles:
                if q in self.conv_quantiles:
                    ax.axvline(
                        self.conv_quantiles[q],
                        linestyle="--",
                        linewidth=2,
                        color='black',
                        alpha=0.7
                    )
                    ax.text(
                        self.conv_quantiles[q],
                        ax.get_ylim()[1],
                        f"{int(q * 100)}%",
                        ha="right",
                        va="top",
                        fontsize=fontsize - 6,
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