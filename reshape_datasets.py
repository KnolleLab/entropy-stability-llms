"""
reshape_datasets.py
--------------------
Reshapes the Spanish (corpus_data_clean5.xlsx) and French (Raw_Data_corrected.xlsx)
datasets into the long-format CSV expected by the entropy pipeline:

    sentence | text_response | Sentence_ID

Usage:
    python reshape_datasets.py --spanish path/to/corpus_data_clean5.xlsx
    python reshape_datasets.py --french  path/to/Raw_Data_corrected.xlsx
    python reshape_datasets.py --spanish ... --french ...   # both at once

Output files (written to the same directory as the script):
    spanish_processed.csv
    french_processed.csv
"""

import argparse
import pandas as pd
from pathlib import Path

# Eliminate spaces
# Eliminate red space



# ---------------------------------------------------------------------------
# Spanish — corpus_data_clean5.xlsx
# ---------------------------------------------------------------------------

def reshape_spanish(path: str) -> pd.DataFrame:
    """
    Source sheets
    -------------
    Sentences : ID (e.g. 'a1') | Sentence (Spanish) | English translation
    Unified   : wide matrix — rows = participants, cols = sentence IDs (a1…a2924)
                Values are harmonised (typo-corrected + singular/plural unified) responses.
                NaN = participant did not see / left blank.
    """
    path = Path(path)

    # 1. Load sentence metadata
    sentences = pd.read_excel(path, sheet_name="Sentences", usecols=["ID", "Sentence"])
    id_to_sentence = sentences.set_index("ID")["Sentence"].to_dict()

    # 2. Load harmonised responses (wide format)
    unified = pd.read_excel(path, sheet_name="Unified", header=0)
    # Rows are participants; columns are sentence IDs (a1, a2, …)

    # 3. Melt to long format
    long = unified.melt(var_name="Sentence_ID", value_name="text_response")

    # 4. Drop missing responses (participant didn't see that sentence or left blank)
    long = long.dropna(subset=["text_response"])
    long = long[long["text_response"].astype(str).str.strip() != ""]

    # 5. Map sentence ID → sentence text
    long["sentence"] = long["Sentence_ID"].map(id_to_sentence)

    # 6. Clean up response strings
    long["text_response"] = long["text_response"].astype(str).str.strip().str.lower()

    # 7. Select and order columns to match pipeline
    long = long[["sentence", "text_response", "Sentence_ID"]].reset_index(drop=True)

    print(f"[Spanish] {long['Sentence_ID'].nunique()} sentences, "
          f"{len(long)} total responses, "
          f"{long.groupby('Sentence_ID').size().describe()['mean']:.1f} responses/sentence (mean)")

    return long


# ---------------------------------------------------------------------------
# French — Raw_Data_corrected.xlsx
# ---------------------------------------------------------------------------

# Feuil1 has an extra metadata column ('Année de naissance') that Feuil2/3 lack.
# Sentence columns start at different positions; we detect them by checking
# which columns are NOT standard metadata fields.

FRENCH_META_COLS = {
    "ID de la réponse",
    "Année de naissance",
    "Genre",
    "Quelle est votre langue maternelle ?",
    "Quelle est votre langue maternelle ? [Commentaire]",
    "Niveau d'étude",
    "Niveau d'étude [Autre]",
    "Dans l'ensemble, mon humeur est : []",
}


def _reshape_french_sheet(df: pd.DataFrame, sheet_offset: int) -> pd.DataFrame:
    """Reshape one French sheet into long format."""

    # Identify sentence columns (everything that is not a metadata column)
    sentence_cols = [c for c in df.columns if c not in FRENCH_META_COLS]

    # Melt
    long = df[sentence_cols].melt(var_name="sentence", value_name="text_response")

    # Drop blanks / NaN
    long = long.dropna(subset=["text_response"])
    long = long[long["text_response"].astype(str).str.strip() != ""]

    # Assign a stable numeric Sentence_ID (offset so IDs don't collide across sheets)
    sentence_index = {s: i + sheet_offset for i, s in enumerate(sentence_cols)}
    long["Sentence_ID"] = long["sentence"].map(sentence_index).apply(lambda x: f"fr{x:04d}")

    # Clean response strings
    long["text_response"] = long["text_response"].astype(str).str.strip().str.lower()

    return long[["sentence", "text_response", "Sentence_ID"]]


def reshape_french(path: str) -> pd.DataFrame:
    """
    Three sheets (Feuil1, Feuil2, Feuil3) each contain a different subset of sentences.
    Sentence stems are used as column headers.
    Participant metadata occupies the first N columns (detected automatically).
    """
    path = Path(path)
    sheets = pd.read_excel(path, sheet_name=None, header=0)  # dict of DataFrames

    parts = []
    offset = 1
    for sheet_name, df in sheets.items():
        part = _reshape_french_sheet(df, sheet_offset=offset)
        n_sents = part["Sentence_ID"].nunique()
        offset += n_sents
        print(f"[French] Sheet '{sheet_name}': {n_sents} sentences, {len(part)} responses")
        parts.append(part)

    long = pd.concat(parts, ignore_index=True)

    print(f"[French] Total: {long['Sentence_ID'].nunique()} sentences, "
          f"{len(long)} total responses, "
          f"{long.groupby('Sentence_ID').size().describe()['mean']:.1f} responses/sentence (mean)")

    return long


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Reshape Spanish/French cloze datasets for entropy pipeline.")
    parser.add_argument("--spanish", type=str, default=None, help="Path to corpus_data_clean5.xlsx")
    parser.add_argument("--french",  type=str, default=None, help="Path to Raw_Data_corrected.xlsx")
    parser.add_argument("--outdir",  type=str, default=".", help="Output directory (default: current dir)")
    args = parser.parse_args()

    if not args.spanish and not args.french:
        parser.error("Provide at least one of --spanish or --french.")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.spanish:
        df_es = reshape_spanish(args.spanish)
        out = outdir / "spanish_processed.csv"
        df_es.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"  → Saved: {out}\n")

    if args.french:
        df_fr = reshape_french(args.french)
        out = outdir / "french_processed.csv"
        df_fr.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"  → Saved: {out}\n")


if __name__ == "__main__":
    main()
