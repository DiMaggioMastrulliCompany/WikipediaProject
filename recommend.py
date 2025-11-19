"""
Article recommender by similarity (TF-IDF centroid cosine).

Quick usage:
    uv run wikipedia_project/recommend.py --titles "Science;Mary Somerville" --k 10

Main options:
    --path PATH              Path to Parquet/CSV (default: processed/articles.parquet with CSV fallback)
    --field FIELD            Text field to use: lemmas|stems|tokens|tokens_nostop (default: lemmas)
    --titles T1;T2           List of visited titles separated by ';'
    --titles-file FILE       File with titles (one per line)
    --urls U1;U2             List of visited URLs separated by ';'
    --urls-file FILE         File with URLs (one per line)
    --k K                    Number of recommendations (default: 10)
    --lang LANG              Filter documents by language (e.g., en); if absent, use all
    --explain-top-terms N    Number of explanatory terms to show (default: 8)
    --output-csv PATH        Export recommendations to CSV

Strategy: compute the query vector as the mean (centroid) of the TF-IDF vectors of the visited documents,
then rank documents by cosine similarity against the centroid, excluding the visited ones.
Also print the terms with the highest contribution to the similarity (c[i]*x[i]).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = os.path.dirname(__file__)
DEFAULT_PARQUET = os.path.join(ROOT, "processed", "articles.parquet")
DEFAULT_CSV = os.path.join(ROOT, "processed", "articles.csv")
STOPWORDS_CUSTOM_PATH = os.path.join(ROOT, "stopwords_custom.txt")


@dataclass
class Args:
    path: Optional[str]
    field: str
    titles: List[str]
    titles_file: Optional[str]
    urls: List[str]
    urls_file: Optional[str]
    k: int
    lang: Optional[str]
    explain_top_terms: int
    output_csv: Optional[str]


def parse_args(argv: Optional[List[str]] = None) -> Args:
    p = argparse.ArgumentParser(description="Recommendations by TF-IDF similarity (centroid cosine)")
    p.add_argument("--path", default=None, help="Path to Parquet/CSV (default: processed/articles.parquet or .csv)")
    p.add_argument("--field", default="lemmas", choices=["lemmas", "stems", "tokens", "tokens_nostop"], help="Text field to use")
    p.add_argument("--titles", type=str, default=None, help="Visited titles separated by ';'")
    p.add_argument("--titles-file", type=str, default=None, help="File with titles, one per line")
    p.add_argument("--urls", type=str, default=None, help="Visited URLs separated by ';'")
    p.add_argument("--urls-file", type=str, default=None, help="File with URLs, one per line")
    p.add_argument("--k", type=int, default=10, help="Number of recommendations")
    p.add_argument("--lang", type=str, default=None, help="Filter by language")
    p.add_argument("--explain-top-terms", type=int, default=8, help="Number of explanatory terms to show")
    p.add_argument("--output-csv", type=str, default=None, help="Export recommendations to CSV")
    a = p.parse_args(argv)

    def split_opt(s: Optional[str]) -> List[str]:
        if not s:
            return []
        return [x.strip() for x in s.split(";") if x.strip()]

    return Args(
        path=a.path,
        field=a.field,
        titles=split_opt(a.titles),
        titles_file=a.titles_file,
        urls=split_opt(a.urls),
        urls_file=a.urls_file,
        k=a.k,
        lang=a.lang,
        explain_top_terms=a.explain_top_terms,
        output_csv=a.output_csv,
    )


def load_dataset(path: Optional[str]) -> pd.DataFrame:
    # Strategy: prefer Parquet, otherwise CSV
    candidates: List[str] = []
    if path:
        candidates.append(path)
    candidates.extend([DEFAULT_PARQUET, DEFAULT_CSV])

    for p in candidates:
        if not p:
            continue
        if not os.path.exists(p):
            continue
        if p.endswith(".parquet"):
            return pd.read_parquet(p)
        else:
            return pd.read_csv(p)
    raise SystemExit("Unable to load dataset. Specify --path to a valid Parquet/CSV.")


def ensure_list_col(df: pd.DataFrame, col: str) -> pd.Series:
    def _to_list(x):
        if isinstance(x, list):
            return x
    # Support NumPy arrays from Parquet
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, tuple):
            return list(x)
        if isinstance(x, str):
            xs = x.strip()
            if xs.startswith("[") and xs.endswith("]"):
                return json.loads(xs)
            return [xs] if xs else []
        return []
    return df[col].map(_to_list)


def build_text_from_field(df: pd.DataFrame, field: str) -> List[str]:
    if field not in df.columns:
        raise SystemExit(f"Campo mancante nel dataset: {field}")
    series = df[field]
    # If CSV, it may be a JSON string -> convert to list
    if series.dtype == object:
        # tenta di riconoscere liste
        series = ensure_list_col(df, field)
    # Now join into a single string
    texts: List[str] = [" ".join(map(str, lst)) for lst in series]
    return texts


def _load_custom_stopwords(path: str) -> Optional[set]:
    if not os.path.exists(path):
        return None
    stop_set = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            w = line.strip()
            if not w or w.startswith("#"):
                continue
            stop_set.add(w)
    return stop_set


def _apply_custom_stopwords(texts: List[str], stop_set: Optional[set]) -> List[str]:
    if not stop_set:
        return texts
    out: List[str] = []
    for t in texts:
        if not t:
            out.append("")
            continue
        toks = t.split()
        toks_f = [tok for tok in toks if tok not in stop_set]
        out.append(" ".join(toks_f))
    return out


def fit_tfidf(docs: List[str], min_df: int = 2, max_df: float = 0.9, ngram_range: Tuple[int, int] = (1, 2)) -> Tuple[TfidfVectorizer, Any]:
    # Replace None with empty string
    docs = [d if isinstance(d, str) else "" for d in docs]
    vect = TfidfVectorizer(min_df=min_df, max_df=max_df, ngram_range=ngram_range)
    X = vect.fit_transform(docs)
    # If degenerate (0 features), further fallback
    if X.shape[1] == 0:
        vect = TfidfVectorizer(min_df=1)
        X = vect.fit_transform(docs)
    return vect, X


def map_titles(df: pd.DataFrame) -> Dict[str, int]:
    m: Dict[str, int] = {}
    for i, t in enumerate(df.get("title", pd.Series([None]*len(df)))):
        if isinstance(t, str) and t.strip():
            m[t.strip().casefold()] = i
    return m


def map_urls(df: pd.DataFrame) -> Dict[str, int]:
    m: Dict[str, int] = {}
    for i, u in enumerate(df.get("url", pd.Series([None]*len(df)))):
        if isinstance(u, str) and u.strip():
            m[u.strip()] = i
    return m


def indices_from_inputs(df: pd.DataFrame, titles: List[str], titles_file: Optional[str], urls: List[str], urls_file: Optional[str]) -> List[int]:
    idxs: List[int] = []
    title_map = map_titles(df)
    url_map = map_urls(df)

    def extend_from_file(path: Optional[str], is_title: bool):
        if not path:
            return []
        with open(path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        return lines

    all_titles = list(titles)
    all_urls = list(urls)
    all_titles.extend(extend_from_file(titles_file, True))
    all_urls.extend(extend_from_file(urls_file, False))

    for t in all_titles:
        key = t.strip().casefold()
        if key in title_map:
            idxs.append(title_map[key])
        else:
            print(f"Title not found: {t}", file=sys.stderr)

    for u in all_urls:
        if u in url_map:
            idxs.append(url_map[u])
        else:
            print(f"URL not found: {u}", file=sys.stderr)

    # Unique and ordered
    seen = set()
    uniq = []
    for i in idxs:
        if i not in seen:
            seen.add(i)
            uniq.append(i)
    return uniq


def centroid_vector(X, rows: List[int]):
    if not rows:
        raise SystemExit("No valid visited article found.")
    sub = X[rows]
    c = sub.mean(axis=0)
    return c


def explain_terms(centroid, doc_vec, vectorizer: TfidfVectorizer, top_n: int = 8) -> List[Tuple[str, float]]:
    # contribution per term = c[i] * x[i]
    # extract the non-null columns of the doc
    dv = doc_vec.tocoo()
    # centroid might be a 1xN matrix
    if hasattr(centroid, "toarray"):
        c_dense = np.asarray(centroid.toarray()).ravel()
    else:
        c_dense = np.asarray(centroid).ravel()

    contribs: List[Tuple[int, float]] = []
    for j, v in zip(dv.col, dv.data):
        contribs.append((j, float(c_dense[j] * v)))
    contribs.sort(key=lambda x: x[1], reverse=True)
    feats = vectorizer.get_feature_names_out()
    return [(feats[j], val) for j, val in contribs[:top_n] if val > 0]


def recommend(df: pd.DataFrame, field: str, visited_idxs: List[int], k: int = 10, lang: Optional[str] = None, explain_top_terms: int = 8):
    if lang:
        df = df[df["lang"] == lang].reset_index(drop=True)
        # Note: if we filter by language, visited indexes may not match anymore.
        # Simple strategy: remap visited via url/title.
        # In the main CLI we filter before resolving indices; here we assume df is already coherent.
    texts = build_text_from_field(df, field)
    # Apply custom stopwords (if file exists)
    custom_stop = _load_custom_stopwords(STOPWORDS_CUSTOM_PATH)
    texts = _apply_custom_stopwords(texts, custom_stop)
    vectorizer, X = fit_tfidf(texts)

    # Remap visited indices on this filtered df if needed
    # We assume visited_idxs are derived from the coherent df before calling this function
    c = centroid_vector(X, visited_idxs)
    c_arr = np.asarray(c)
    if c_arr.ndim == 1:
        c_arr = c_arr.reshape(1, -1)
    sims = cosine_similarity(c_arr, X).ravel()

    # exclude visited
    mask = np.ones(len(df), dtype=bool)
    mask[visited_idxs] = False
    sims[~mask] = -1.0

    topk_idx = np.argsort(-sims)[:k]

    results: List[Dict[str, Any]] = []
    for j in topk_idx:
        doc_vec = X[j]
        terms = explain_terms(c, doc_vec, vectorizer, top_n=explain_top_terms)
        results.append({
            "rank": len(results) + 1,
            "title": df.at[j, "title"] if "title" in df.columns else None,
            "url": df.at[j, "url"] if "url" in df.columns else None,
            "score": float(sims[j]),
            "top_terms": terms,
        })
    return results, df


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    df = load_dataset(args.path)

    # Filter by language if requested BEFORE resolving indices
    if args.lang and "lang" in df.columns:
        df = df[df["lang"] == args.lang].reset_index(drop=True)

    visited = indices_from_inputs(df, args.titles, args.titles_file, args.urls, args.urls_file)
    if not visited:
        print("Specify at least one valid title or URL (see --titles/--urls)", file=sys.stderr)
        return 1

    results, df_used = recommend(df, args.field, visited, k=args.k, lang=None, explain_top_terms=args.explain_top_terms)

    # Print results
    for r in results:
        print(f"{r['rank']:>2}. {r.get('title') or ''} | {r.get('url') or ''} | score={r['score']:.4f}")
        if r['top_terms']:
            terms_str = ", ".join([f"{t}({v:.3f})" for t, v in r['top_terms']])
            print(f"   top_terms: {terms_str}")

    # Export CSV if requested
    if args.output_csv:
        out_rows = []
        for r in results:
            row = r.copy()
            row["top_terms"] = json.dumps(row.get("top_terms", []), ensure_ascii=False)
            out_rows.append(row)
        pd.DataFrame(out_rows).to_csv(args.output_csv, index=False)
        print("Saved:", os.path.abspath(args.output_csv))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
