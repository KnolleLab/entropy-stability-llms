"""Figures for the LLM entropy analyses."""
import string
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
import seaborn as sns

from entropy_llms_utils import cleaning_metrics, lins_ccc

# Wong (2011) colourblind-safe colours, as in entropy_stability/entropy_processor.py
COLORS = {
    'german': '#CC78BC',
    'english': '#029E73',
    'french': '#0072B2',
    'spanish': '#E69F00',
    'high_error': '#E63946',
    'llm': '#4A4A4A',
}

# JSD figure: one colour and marker per model family (English and German counterparts share them)
JSD_COLORS = {
    'GPT-2 XL': '#D55E00', 'German GPT-2': '#D55E00',
    'RoBERTa-base': '#009E73', 'GottBERT': '#009E73',
    'Qwen2.5-1.5B': '#0072B2',
    'Llama-2-7B-Chat': '#CC79A7',
    'Llama-2-7B': '#E69F00',
    'GPT-4o (sampling)': '#000000',
}
JSD_MARKERS = {
    'GPT-2 XL': 'D', 'German GPT-2': 'D',
    'RoBERTa-base': '^', 'GottBERT': '^',
    'Qwen2.5-1.5B': 's',
    'Llama-2-7B-Chat': 'P',
    'Llama-2-7B': 'X',
    'GPT-4o (sampling)': 'o',
}

def _add_panel_label(ax, label, fontsize=40, x=-0.12, dy=12):
    """Bold panel letter at the top left, dy points above the axes (aligns panels of different heights)."""
    ax.annotate(label, xy=(x, 1.0), xycoords="axes fraction", xytext=(0, dy), textcoords="offset points",
                fontsize=fontsize, fontweight="bold", va="bottom", ha="left", annotation_clip=False)


def _save(fig, save_stem, dpi=300):
    """Save as <stem>.png and <stem>.pdf."""
    stem = Path(save_stem)
    fig.savefig(stem.with_suffix('.png'), dpi=dpi, bbox_inches='tight')
    fig.savefig(stem.with_suffix('.pdf'), bbox_inches='tight')


def plot_entropy_comparison(df, color, fig, gs, x_col="entropy", y_col="entropy_freq",
                            label_x="Human entropy (bits)", label_y="GPT-4o entropy (bits)",
                            fontsize=16, highlight_errors=True):
    """Model vs. human entropy with marginal histograms, annotated with bias, MAE and CCC."""
    errors = df[y_col] - df[x_col]
    bias, mae = errors.mean(), np.mean(np.abs(errors))
    ccc = lins_ccc(df[x_col], df[y_col])

    ax_joint = fig.add_subplot(gs[1:, :-1])
    ax_xhist = fig.add_subplot(gs[0, :-1], sharex=ax_joint)
    ax_yhist = fig.add_subplot(gs[1:, -1], sharey=ax_joint)

    ax_joint.scatter(df[x_col], df[y_col], alpha=0.6, color=color)
    max_e = max(df[x_col].max(), df[y_col].max())
    ax_joint.plot([0, max_e], [0, max_e], "k--", linewidth=1)

    if highlight_errors:            # circle the largest over- and underestimate
        extremes = df.index.isin([errors.idxmax(), errors.idxmin()])
        ax_joint.scatter(df.loc[extremes, x_col], df.loc[extremes, y_col], s=120, facecolors="none",
                         edgecolors=COLORS["high_error"], linewidth=2, zorder=5)

    ax_xhist.hist(df[x_col], bins=30, color=color, alpha=0.7)
    ax_yhist.hist(df[y_col], bins=30, orientation="horizontal", color=COLORS["llm"], alpha=0.7)
    ax_xhist.axis("off")
    ax_yhist.axis("off")

    ax_joint.set_xlabel(label_x, fontsize=fontsize)
    ax_joint.set_ylabel(label_y, fontsize=fontsize)
    ax_joint.tick_params(axis='both', which='major', labelsize=fontsize)
    ax_joint.text(0.05, 0.9, f"Bias = {bias:.2f} bits\nMAE = {mae:.2f} bits\nCCC = {ccc:.2f}",
                  transform=ax_joint.transAxes, ha="left", va="top", fontsize=fontsize - 2,
                  bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
    return ax_joint


def plot_grid_search_ccc(grids, selected, cmaps=None, fontsize=12, save_stem=None):
    """
    CCC over temperature × top-k for several models (Supplementary Fig. S2).
    grids: {model label: {'german': df, 'english': df}}, one row of panels per model, German left.
    selected: (temperature, top_k) used for all models, outlined in black in every panel.
    The best cell of each panel by CCC is marked with a star. All panels share one CCC range.
    """
    models = list(grids)
    cmaps = cmaps or {}
    default_cmaps = iter(['Blues', 'Oranges', 'Greens', 'Purples'])
    values = [g['ccc'] for gs in grids.values() for g in gs.values()]
    vmin, vmax = min(v.min() for v in values), max(v.max() for v in values)

    fig, axes = plt.subplots(len(models), 2, figsize=(11.5, 4.3 * len(models)), squeeze=False)
    fig.subplots_adjust(right=0.90, wspace=0.18, hspace=0.32)
    labels = iter(string.ascii_uppercase)
    for r, model in enumerate(models):
        cmap = cmaps.get(model) or next(default_cmaps)
        pos = axes[r, 1].get_position()
        cax = fig.add_axes([0.93, pos.y0, 0.012, pos.height])
        for c, lang in enumerate(['german', 'english']):
            ax = axes[r, c]
            pivot = (grids[model][lang].pivot(index='temperature', columns='top_k', values='ccc')
                     .sort_index(ascending=False))      # highest temperature at the top
            pivot.index = [f"{t:g}" for t in pivot.index]
            sns.heatmap(pivot, annot=True, fmt='.3f', annot_kws={'fontsize': fontsize - 3}, cmap=cmap,
                        vmin=vmin, vmax=vmax, ax=ax, cbar=(c == 1), cbar_ax=cax if c == 1 else None,
                        cbar_kws={'label': f'CCC with human entropy ({model})'})
            ax.set_xlabel('top-k', fontsize=fontsize)
            ax.set_ylabel('temperature', fontsize=fontsize)
            ax.tick_params(axis='both', which='major', labelsize=fontsize - 1)
            ax.tick_params(axis='y', rotation=0)
            ax.set_title(f"{model}, {lang.capitalize()}", fontsize=fontsize + 1)

            rows, cols = list(pivot.index), list(pivot.columns)
            i, j = rows.index(f"{selected[0]:g}"), cols.index(selected[1])
            ax.add_patch(Rectangle((j, i), 1, 1, fill=False, edgecolor='black', linewidth=3, clip_on=False))
            bi, bj = np.unravel_index(np.nanargmax(pivot.to_numpy()), pivot.shape)
            ax.plot(bj + 0.87, bi + 0.52, marker='*', markersize=12, markerfacecolor='white',
                    markeredgecolor='black', markeredgewidth=0.8)

            ax.text(-0.12, 1.06, next(labels), transform=ax.transAxes, fontsize=fontsize + 6,
                    fontweight='bold', ha='left', va='bottom')
    if save_stem:
        stem = Path(save_stem)
        fig.savefig(stem.with_suffix('.pdf'), bbox_inches='tight')
        fig.savefig(stem.with_suffix('.png'), dpi=300, bbox_inches='tight')
    return fig, axes


def plot_raw_vs_cleaned_entropy(comparison, metrics=None, languages=('German', 'English'), ncols=3,
                                panel_size=3.5, fontsize=11, save_stem=None):
    """Entropy before vs. after removing other-language words: one panel per model, languages overlaid."""
    models = list(dict.fromkeys(comparison['model']))
    if metrics is None:
        metrics = cleaning_metrics(comparison)

    nrows = int(np.ceil(len(models) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size * ncols, panel_size * nrows), squeeze=False)
    flat = axes.ravel()

    for ax, model, letter in zip(flat, models, string.ascii_uppercase):
        sub = comparison[comparison['model'] == model]
        lims = [min(sub['entropy_raw'].min(), sub['entropy_cleaned'].min()) - 0.2,
                max(sub['entropy_raw'].max(), sub['entropy_cleaned'].max()) + 0.2]
        ax.plot(lims, lims, color='#999999', linestyle=':', linewidth=1, zorder=1)

        notes = []
        for language in languages:
            g = sub[sub['language'] == language]
            if g.empty:
                continue
            color = COLORS[language.lower()]
            ax.scatter(g['entropy_raw'], g['entropy_cleaned'], s=16, color=color, alpha=0.6,
                       linewidths=0, zorder=2, label=language)
            m = metrics[(metrics['model'] == model) & (metrics['language'] == language)]
            if not m.empty:
                notes.append((color, f"r = {m.iloc[0]['r_raw_cleaned']:.4f}"))

        for i, (color, text) in enumerate(notes):      # below the identity line, where no points are
            ax.text(0.97, 0.06 + 0.07 * (len(notes) - 1 - i), text, transform=ax.transAxes,
                    fontsize=fontsize - 3, color=color, va='bottom', ha='right')

        ax.set_xlim(*lims)
        ax.set_ylim(*lims)
        ax.set_aspect('equal', adjustable='box')
        ax.set_title(model, fontsize=fontsize)
        ax.legend(fontsize=fontsize - 3, loc='upper left', framealpha=0.9)
        ax.grid(linestyle='--', linewidth=0.5, alpha=0.4)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=fontsize - 2)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
        _add_panel_label(ax, letter, fontsize=fontsize + 3, x=-0.16)

    for ax in flat[len(models):]:
        ax.set_visible(False)
    for col in range(ncols):            # x label on the lowest visible panel of each column
        visible = [axes[r, col] for r in range(nrows) if axes[r, col].get_visible()]
        if visible:
            visible[-1].set_xlabel('Entropy before cleaning (bits)', fontsize=fontsize)
    for row in axes:
        row[0].set_ylabel('Entropy after cleaning (bits)', fontsize=fontsize)

    fig.tight_layout()
    if save_stem is not None:
        _save(fig, save_stem)
    plt.show()
    return fig, axes


def plot_llm_convergence_grid(pipelines, fontsize=35, save_stem=None):
    """
    One row per language: GPT-4o convergence trajectories (left) and entropy vs. convergence point (right),
    laid out like the human-data figure in determine_stability.ipynb.
    """
    n = len(pipelines)
    fig = plt.figure(figsize=(30, 15 * n))
    gs = fig.add_gridspec(n, 2, hspace=0.3, wspace=0.25)

    for row, (lang, pipe) in enumerate(pipelines):
        color = pipe.cfg.color_palette.get(lang, COLORS['llm'])
        label_a, label_b = string.ascii_uppercase[2 * row], string.ascii_uppercase[2 * row + 1]

        ax_conv = fig.add_subplot(gs[row, 0])
        pipe.plot_global_with_stability(color=color, fontsize=fontsize, ax=ax_conv)
        _add_panel_label(ax_conv, label_a, fontsize=fontsize)

        gs_corr = gs[row, 1].subgridspec(4, 4)
        ax_sc = fig.add_subplot(gs_corr[1:, :-1])
        ax_xh = fig.add_subplot(gs_corr[0, :-1], sharex=ax_sc)
        ax_yh = fig.add_subplot(gs_corr[1:, -1], sharey=ax_sc)
        pipe.plot_convergence_vs_entropy(color=color, fontsize=fontsize, ax_scatter=ax_sc,
                                         ax_xhist=ax_xh, ax_yhist=ax_yh)
        _add_panel_label(ax_xh, label_b, fontsize=fontsize, x=-0.20)   # level with the left panel's top

    if save_stem is not None:
        _save(fig, save_stem)
    return fig


def plot_jsd_by_quartile(summary_df, languages=('German', 'English'), panel_labels=('A', 'B'),
                         figsize=(11, 4.6), fontsize=11, save_path=None):
    """Mean JSD per human-entropy quartile, one panel per language (logit-based dashed, sampling solid)."""
    fig, axes = plt.subplots(1, len(languages), figsize=figsize, sharey=True, squeeze=False)
    axes = axes[0]

    for ax, lang, panel_label in zip(axes, languages, panel_labels):
        sub = summary_df[summary_df['language'] == lang]
        for name, g in sub.groupby('model', sort=False):
            g = g.sort_values('entropy_quartile')
            logit = 'sampling' not in name.lower()
            ax.plot(range(len(g)), g['mean_jsd'], linestyle='--' if logit else '-',
                    linewidth=1.8 if logit else 2.6, marker=JSD_MARKERS.get(name, 'o'),
                    color=JSD_COLORS.get(name), markersize=7, label=name, zorder=3)

        ticks = sub.sort_values('entropy_quartile').drop_duplicates('entropy_quartile')
        ax.set_xticks(range(len(ticks)))
        ax.set_xticklabels([f"{q}\n{r}" for q, r in zip(ticks['entropy_quartile'], ticks['entropy_range'])],
                           fontsize=fontsize - 2)
        ax.set_xlabel('Human entropy quartile (bits)', fontsize=fontsize)
        ax.set_title(lang, fontsize=fontsize + 1)
        ax.set_ylim(0, 1)
        ax.grid(axis='y', linestyle='--', linewidth=0.5, alpha=0.4)
        ax.set_axisbelow(True)
        ax.legend(fontsize=fontsize - 2, loc='lower right', framealpha=0.95)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
        ax.text(-0.12, 1.06, panel_label, transform=ax.transAxes, fontsize=fontsize + 3,
                fontweight='bold', ha='left', va='bottom')

    axes[0].set_ylabel('Jensen–Shannon divergence (bits)', fontsize=fontsize)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    return fig, axes
