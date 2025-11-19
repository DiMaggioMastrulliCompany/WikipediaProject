import pandas as pd
from collections import Counter
import os

PARQUET_PATH = os.path.join("processed", "articles.parquet")
TOP_N = 200

def analyze_lemma_frequencies(path: str, top_n: int):
    """Loads the processed articles and prints the most common lemmas."""
    print(f"Loading data from: {path}")
    if not os.path.exists(path):
        print(f"Error: File not found at '{path}'. Please run preprocess.py first.")
        return

    df = pd.read_parquet(path)

    print(f"Found {len(df)} articles. Counting lemma frequencies...")

    lemma_counts = Counter()
    for raw in df['lemmas']:
        lemmas = list(raw.tolist())
        if lemmas:
            lemma_counts.update(str(x) for x in lemmas if x)

    print(f"\n--- Top {top_n} Most Frequent Lemmas ---")
    print("Inspect this list for words to add to your custom stopword list.")
    print("-" * 35)

    for i, (lemma, count) in enumerate(lemma_counts.most_common(top_n)):
        print(f"{i+1:>3}. {lemma:<20} {count}")

if __name__ == "__main__":
    analyze_lemma_frequencies(PARQUET_PATH, TOP_N)
