#!/usr/bin/env python3
"""
Statistics and charts for the processed wiki dataset.
- Print basic counts
- Top global lemmas
- Histograms of document lengths and unique lemmas
- Save figures in processed/
"""
from __future__ import annotations

import os
import json
from collections import Counter
from typing import List

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

ROOT = os.path.dirname(__file__)
PARQUET = os.path.join(ROOT, "processed", "articles.parquet")
OUT_DIR = os.path.join(ROOT, "processed")


def load_df() -> pd.DataFrame:
    return pd.read_parquet(PARQUET)


def assert_list_column(df: pd.DataFrame, col: str) -> List[List[str]]:
    if col not in df.columns:
        raise KeyError(f"Required column '{col}' not found in dataset")
    values_raw = df[col].tolist()
    values: List[List[str]] = []
    for i, v in enumerate(values_raw):
        if isinstance(v, list):
            values.append(v)
        else:
            # Accept numpy arrays from Parquet and convert
            import numpy as np
            if isinstance(v, np.ndarray):
                values.append(v.tolist())
            elif isinstance(v, tuple):
                values.append(list(v))
            else:
                raise TypeError(
                    f"Column '{col}' must be list-like; row {i} has {type(v).__name__}."
                )
    return values


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_df()

    print("Rows:", len(df))
    if "lang" in df.columns:
        print("Lang counts:\n", df["lang"].value_counts())

    # Corpus overview: total articles, total tokens, vocabulary size
    total_articles = int(len(df))

    # Total tokens: prefer precomputed n_tokens; else derive from tokens/tokens_nostop
    total_tokens = None
    if "n_tokens" in df.columns:
        try:
            total_tokens = int(df["n_tokens"].dropna().sum())
        except Exception:
            total_tokens = None
    if total_tokens is None:
        token_source = None
        for cand in ["tokens", "tokens_nostop"]:
            if cand in df.columns:
                token_source = cand
                break
        if token_source is not None:
            total_tokens = int(
                df[token_source]
                .map(lambda x: len(x) if isinstance(x, list) else 0)
                .sum()
            )

    # Vocabulary size (unique terms) – strictly from lemmas
    vocab_source = "lemmas"
    lemmas_lists_for_vocab = assert_list_column(df, vocab_source)
    vocab_counter = Counter()
    for lst in lemmas_lists_for_vocab:
        vocab_counter.update([t for t in lst if t])
    vocab_size = int(len(vocab_counter))

    # Save corpus overview as text, json, and a simple bar chart
    overview_txt = os.path.join(OUT_DIR, "corpus_overview.txt")
    overview_json = os.path.join(OUT_DIR, "corpus_overview.json")
    with open(overview_txt, "w", encoding="utf-8") as f:
        f.write(f"total_articles\t{total_articles}\n")
        if total_tokens is not None:
            f.write(f"total_tokens\t{total_tokens}\n")
        if vocab_size is not None:
            f.write(f"vocab_size_{vocab_source}\t{vocab_size}\n")
    with open(overview_json, "w", encoding="utf-8") as f:
        json.dump({
            "total_articles": total_articles,
            "total_tokens": total_tokens,
            "vocab_size": vocab_size,
            "vocab_source": vocab_source,
        }, f, ensure_ascii=False, indent=2)

    # Bar chart with available metrics
    overview_labels = ["articles"]
    overview_values = [total_articles]
    if total_tokens is not None:
        overview_labels.append("tokens")
        overview_values.append(total_tokens)
    overview_labels.append(f"vocab ({vocab_source})")
    overview_values.append(vocab_size)
    plt.figure(figsize=(8, 4))
    bars = plt.bar(overview_labels, overview_values, color=["#2f5597", "#70ad47", "#c55a11"])  # type: ignore[list-item]
    for b in bars:
        height = b.get_height()
        plt.text(b.get_x() + b.get_width() / 2, height, f"{int(height):,}", ha="center", va="bottom")
    plt.title("Corpus overview")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_corpus_overview.png"), dpi=150)
    plt.close()

    # Top global lemmas (no alternate sources)
    lemmas_lists = assert_list_column(df, "lemmas")
    cnt = Counter()
    for lst in lemmas_lists:
        cnt.update([t for t in lst if t])
    top_terms = cnt.most_common(30)
    print("Top 30 lemmas:")
    for w, c in top_terms:
        print(f"{w}\t{c}")

    # Plot top-20 horizontal bars
    words, counts = zip(*top_terms[:20]) if top_terms else ([], [])
    if words:
        plt.figure(figsize=(10, 5))
        y_pos = range(len(words))
        plt.barh(y_pos, list(counts), color="#4472c4")
        plt.yticks(y_pos, list(words))
        plt.title("Top lemmas (20)")
        plt.xlabel("Frequency")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "fig_top_lemmas.png"), dpi=150)
        plt.close()

    # Export unified top terms CSV (first 200) with fixed source
    with open(os.path.join(OUT_DIR, "top_terms.csv"), "w", encoding="utf-8") as f:
        f.write("term,count,source\n")
        for w, c in cnt.most_common(200):
            f.write(f"{w},{c},lemmas\n")

    # Create a simple table image for top 20
    if words:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.axis('off')
        table_data = [[i+1, w, counts[i]] for i, w in enumerate(words)]
        table = ax.table(cellText=table_data, colLabels=["#", "term", "count"], loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.2)
        plt.title("Top lemmas (table)")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "fig_top_lemmas_table.png"), dpi=150)
        plt.close()

    # Histograms
    for col, title in [
        ("n_tokens", "Distribution of n_tokens"),
        ("n_unique_lemmas", "Distribution of unique lemmas"),
    ]:
        if col not in df.columns:
            raise KeyError(f"Required column '{col}' not found for histogram '{title}'")
        plt.figure(figsize=(8, 4))
        plt.hist(df[col].dropna(), bins=30, color="#70ad47", edgecolor="black")
        plt.title(title)
        plt.xlabel(col)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"fig_{col}.png"), dpi=150)
        plt.close()

    # Additional histograms if stems / tokens_nostop counts exist or can be derived
    if "stems" in df.columns and "n_unique_stems" in df.columns:
        plt.figure(figsize=(8, 4))
        plt.hist(df["n_unique_stems"].dropna(), bins=30, color="#ffc000", edgecolor="black")
        plt.title("Distribution of unique stems")
        plt.xlabel("n_unique_stems")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "fig_n_unique_stems.png"), dpi=150)
        plt.close()

    if "tokens_nostop" in df.columns:
        # derive length strictly using list-like assertion (accept ndarray/tuple)
        tokens_nostop_lists = assert_list_column(df, "tokens_nostop")
        tokens_nostop_lens = [len(lst) for lst in tokens_nostop_lists]
        plt.figure(figsize=(8, 4))
        plt.hist(tokens_nostop_lens, bins=30, color="#5b9bd5", edgecolor="black")
        plt.title("Distribution of n_tokens_nostop")
        plt.xlabel("n_tokens_nostop")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "fig_n_tokens_nostop.png"), dpi=150)
        plt.close()

    # Language distribution bar chart
    if "lang" in df.columns:
        lang_counts = df["lang"].value_counts()
        plt.figure(figsize=(8, 4))
        lang_counts.plot(kind="bar", color="#646464")
        plt.title("Language distribution")
        plt.xlabel("Language")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "fig_lang_distribution.png"), dpi=150)
        plt.close()

    # Top stems chart
    if "stems" in df.columns:
        stems_lists = df["stems"].tolist()
        stem_counter = Counter()
        for lst in stems_lists:
            if isinstance(lst, list):
                stem_counter.update([s for s in lst if s])
        top_stems = stem_counter.most_common(20)
        if top_stems:
            stems_words, stems_counts = zip(*top_stems)
            plt.figure(figsize=(10, 5))
            y_pos = range(len(stems_words))
            plt.barh(y_pos, stems_counts, color="#c55a11")
            plt.yticks(y_pos, stems_words)
            plt.title("Top stems (20)")
            plt.xlabel("Frequency")
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, "fig_top_stems.png"), dpi=150)
            plt.close()
            # Export CSV
            with open(os.path.join(OUT_DIR, "top_stems.csv"), "w", encoding="utf-8") as f:
                f.write("stem,count\n")
                for w, c in stem_counter.most_common(100):
                    f.write(f"{w},{c}\n")

    # Bigrams from lemmas only
    def bigrams(seq):
        for i in range(len(seq) - 1):
            yield (seq[i], seq[i+1])
    lemmas_for_bigrams = assert_list_column(df, "lemmas")
    bigram_counter = Counter()
    for lst in lemmas_for_bigrams:
        bigram_counter.update([" ".join(bg) for bg in bigrams(lst)])
    top_bigrams = bigram_counter.most_common(20)
    if top_bigrams:
        bg_words, bg_counts = zip(*top_bigrams)
        plt.figure(figsize=(10, 5))
        y_pos = range(len(bg_words))
        plt.barh(y_pos, bg_counts, color="#9e480e")
        plt.yticks(y_pos, bg_words)
        plt.title("Top bigrams (20)")
        plt.xlabel("Frequency")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "fig_top_bigrams.png"), dpi=150)
        plt.close()
        # Export CSV
        with open(os.path.join(OUT_DIR, "top_bigrams.csv"), "w", encoding="utf-8") as f:
            f.write("bigram,count\n")
            for w, c in bigram_counter.most_common(200):
                f.write(f"{w},{c}\n")

    # Entities frequency (if entities column exists as list of dicts)
    if "entities" in df.columns:
        ent_counter = Counter()
        label_counter = Counter()
        for ents in df["entities"]:
            if isinstance(ents, list):
                for e in ents:
                    if isinstance(e, dict):
                        txt = e.get("text")
                        lbl = e.get("label")
                        if txt:
                            ent_counter.update([txt])
                        if lbl:
                            label_counter.update([lbl])
        # Top entity texts
        top_entities = ent_counter.most_common(20)
        if top_entities:
            ent_words, ent_counts = zip(*top_entities)
            plt.figure(figsize=(10, 5))
            y_pos = range(len(ent_words))
            plt.barh(y_pos, ent_counts, color="#4bacc6")
            plt.yticks(y_pos, ent_words)
            plt.title("Top entities (20) by text")
            plt.xlabel("Frequency")
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, "fig_top_entities.png"), dpi=150)
            plt.close()
            with open(os.path.join(OUT_DIR, "top_entities.csv"), "w", encoding="utf-8") as f:
                f.write("entity_text,count\n")
                for w, c in ent_counter.most_common(200):
                    f.write(f"{w},{c}\n")
        # Entity labels distribution
        if label_counter:
            plt.figure(figsize=(8, 4))
            lab_words, lab_counts = zip(*label_counter.most_common())
            y_pos = range(len(lab_words))
            plt.barh(y_pos, lab_counts, color="#31859c")
            plt.yticks(y_pos, lab_words)
            plt.title("Entity label distribution")
            plt.xlabel("Count")
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, "fig_entity_labels.png"), dpi=150)
            plt.close()
            with open(os.path.join(OUT_DIR, "entity_labels.csv"), "w", encoding="utf-8") as f:
                f.write("label,count\n")
                for w, c in label_counter.most_common():
                    f.write(f"{w},{c}\n")

    # TF-IDF similarity metrics
    def build_texts_for_tfidf(doc_df: pd.DataFrame, col: str) -> List[str]:
        lists = assert_list_column(doc_df, col)
        return [" ".join(str(x) for x in lst) for lst in lists]

    # TF-IDF similarity metrics based strictly on lemmas
    tfidf_source_col = "lemmas"
    texts_for_vect = build_texts_for_tfidf(df, tfidf_source_col)
    vect = TfidfVectorizer(min_df=2, max_df=0.9)
    X = vect.fit_transform(texts_for_vect)
    # Sampling for similarity due to potential size
    n_docs = X.shape[0]
    rng = np.random.default_rng(10)
    sample_size = min(400, n_docs)
    sample_indices = rng.choice(n_docs, size=sample_size, replace=False)
    X_sample = X[sample_indices]
    sims_matrix = cosine_similarity(X_sample)
    # Histogram of off-diagonal similarities
    tri_vals = sims_matrix[np.triu_indices(sample_size, k=1)]
    plt.figure(figsize=(8, 4))
    plt.hist(tri_vals, bins=40, color="#8064a2", edgecolor="black")
    plt.title("Pairwise cosine similarity (sample)")
    plt.xlabel("Cosine similarity")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_similarity_hist.png"), dpi=150)
    plt.close()
    # Heatmap of a smaller subset (e.g., first 50 of sample)
    heat_n = min(50, sample_size)
    heat_data = sims_matrix[:heat_n, :heat_n]
    plt.figure(figsize=(6, 5))
    plt.imshow(heat_data, aspect='auto', cmap='viridis')
    plt.colorbar(label='Cosine')
    plt.title("Similarity heatmap (subset)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_similarity_heatmap.png"), dpi=150)
    plt.close()
    # Export basic similarity stats
    with open(os.path.join(OUT_DIR, "similarity_stats.txt"), "w", encoding="utf-8") as f:
        f.write(f"sample_size={sample_size}\n")
        f.write(f"mean={tri_vals.mean():.6f}\n")
        f.write(f"median={np.median(tri_vals):.6f}\n")
        f.write(f"std={tri_vals.std():.6f}\n")

    # Targeted similarity example: 3-4 related + 1 unrelated
    # Choose a seed doc with enough tokens
    if "n_tokens" not in df.columns:
        raise KeyError("Required column 'n_tokens' not found for similarity example selection")
    candidates = np.array(df.index[df["n_tokens"].fillna(0) > 10])
    if len(candidates) == 0:
        raise ValueError("No documents with n_tokens > 10 for similarity example")
    seed_idx = int(rng.choice(candidates))

    # Similarities to all docs
    sims_full = cosine_similarity(X[seed_idx], X).ravel()
    order = np.argsort(-sims_full)
    # Pick top related excluding itself
    related = [int(i) for i in order if int(i) != seed_idx][:3]
    # Pick an unrelated document (lowest similarity among those with enough tokens)
    valid_unrel = np.array([i for i in df.index if i not in {seed_idx, *related}])
    if len(valid_unrel) == 0:
        raise ValueError("No candidate document available for unrelated example")
    unrel_idx = int(valid_unrel[np.argmin(sims_full[valid_unrel])])

    chosen = [seed_idx] + related + [unrel_idx]
    chosen_titles = []
    if "title" not in df.columns:
        raise KeyError("Required column 'title' not found for similarity example titles")
    for i in chosen:
        t = df.iloc[i]["title"]
        chosen_titles.append(str(t))

    sub = cosine_similarity(X[chosen], X[chosen])
    # Save heatmap
    plt.figure(figsize=(5, 4))
    plt.imshow(sub, cmap='viridis', vmin=0, vmax=1)
    plt.colorbar(label='Cosine')
    plt.xticks(range(len(chosen_titles)), chosen_titles, rotation=45, ha='right')
    plt.yticks(range(len(chosen_titles)), chosen_titles)
    plt.title("Similarity example (3-4 related + 1 unrelated)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_similarity_example.png"), dpi=150)
    plt.close()

    # Export CSV matrix
    with open(os.path.join(OUT_DIR, "similarity_example.csv"), "w", encoding="utf-8") as f:
        f.write("," + ",".join(chosen_titles) + "\n")
        for i, row in enumerate(sub):
            f.write(chosen_titles[i] + "," + ",".join(f"{v:.6f}" for v in row) + "\n")

    # Save titles list
    with open(os.path.join(OUT_DIR, "similarity_example_titles.txt"), "w", encoding="utf-8") as f:
        for t in chosen_titles:
            f.write(t + "\n")

    # Export top lemmas CSV (legacy separate file for compatibility)
    lemmas_lists_export = assert_list_column(df, "lemmas")
    lemma_counter = Counter()
    for lst in lemmas_lists_export:
        lemma_counter.update([t for t in lst if t])
    with open(os.path.join(OUT_DIR, "top_lemmas.csv"), "w", encoding="utf-8") as f:
        f.write("lemma,count\n")
        for w, c in lemma_counter.most_common(200):
            f.write(f"{w},{c}\n")

    print("Figures saved to:", OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
