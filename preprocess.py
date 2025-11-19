import json
import os
import re
from dataclasses import dataclass, field
from typing import Iterable, List, Dict, Any, Optional, Tuple

import pandas as pd
from tqdm import tqdm
from unidecode import unidecode

import nltk
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
from langdetect import detect
import spacy
import importlib
for pkg in ["punkt", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(pkg)

spacy_model_name = "en_core_web_sm"
if importlib.util.find_spec(spacy_model_name) is None:
    spacy.cli.download(spacy_model_name)


@dataclass
class PreprocessConfig:
    input_path: str = "wikipedia_articles_structured.jsonl"
    output_path: str = "processed/articles.parquet"
    output_csv_path: Optional[str] = "processed/articles.csv"
    deaccent: bool = True
    lower: bool = True
    remove_punct: bool = True
    remove_digits: bool = False
    remove_urls: bool = True
    url_placeholder: Optional[str] = None  # e.g., "<URL>"; if None and remove_urls=True, they're removed
    remove_mentions: bool = True
    mention_placeholder: Optional[str] = None  # e.g., "<USER>"
    normalize_numbers: bool = True  # e.g., 1,000 -> 1000
    keep_numbers: bool = True  # include numbers as token if tokenizer supports it
    acronyms_whitelist: List[str] = field(default_factory=lambda: ["NASA", "UNESCO", "EU", "USA"])
    spacy_model_map: Dict[str, str] = field(default_factory=lambda: {"en": "en_core_web_sm"})  # Add other models in case of non-english articles


def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _remove_or_replace(pattern: str, text: str, placeholder: Optional[str]) -> str:
    if placeholder is not None:
        return re.sub(pattern, placeholder, text)
    return re.sub(pattern, " ", text)


def basic_clean(text: str, *, lower: bool, deaccent_flag: bool, cfg: PreprocessConfig) -> str:
    x = text.strip()
    if deaccent_flag:
        x = unidecode(x)
    # Remove/replace URLs and @mentions if requested
    if cfg.remove_urls:
        x = _remove_or_replace(r"https?://\S+", x, cfg.url_placeholder)
    if cfg.remove_mentions:
        x = _remove_or_replace(r"@[A-Za-z0-9_]+", x, cfg.mention_placeholder)
    if lower:
        x = x.lower()
    # collapse whitespace
    x = re.sub(r"\s+", " ", x)
    return x


def _load_spacy_model_for_lang(lang: str, cfg: PreprocessConfig):
    model_name = cfg.spacy_model_map[lang]
    return spacy.load(model_name)  # type: ignore


lang_map = {"af": "afrikaans", "ar": "arabic", "bg": "bulgarian", "bn": "bengali", "ca": "catalan", "cs": "czech", "cy": "welsh", "da": "danish", "de": "german", "el": "greek", "en": "english", "es": "spanish", "et": "estonian", "fa": "persian", "fi": "finnish", "fr": "french", "gu": "gujarati", "he": "hebrew", "hi": "hindi", "hr": "croatian", "hu": "hungarian", "id": "indonesian", "it": "italian", "ja": "japanese", "kn": "kannada", "ko": "korean", "lt": "lithuanian", "lv": "latvian", "mk": "macedonian", "ml": "malayalam", "mr": "marathi", "ne": "nepali", "nl": "dutch", "no": "norwegian", "pa": "punjabi", "pl": "polish", "pt": "portuguese", "ro": "romanian", "ru": "russian", "sk": "slovak", "sl": "slovene", "so": "somali", "sq": "albanian", "sv": "swedish", "sw": "swahili", "ta": "tamil", "te": "telugu", "th": "thai", "tl": "tagalog", "tr": "turkish", "uk": "ukrainian", "ur": "urdu", "vi": "vietnamese", "zh-cn": "chinese", "zh-tw": "chinese"}


def _stopwords_for_lang(lang: str) -> set:
    """Return stopwords for the specified language."""
    name = lang_map[lang]
    return set(stopwords.words(name))


def _snowball_for_lang(lang: str):
    """Return a Snowball stemmer for the specified language."""
    name = lang_map[lang]
    return SnowballStemmer(name)


def _apply_acronym_whitelist(tokens: List[str], whitelist: List[str]) -> List[str]:
    if not whitelist:
        return tokens
    wl = {w.lower(): w for w in whitelist}
    out: List[str] = []
    for t in tokens:
        out.append(wl.get(t.lower(), t))
    return out


def detect_language(text_raw: str) -> str:
    """Detect language using langdetect.
    Inputs: raw text string
    Outputs: ISO language code (e.g., 'en')
    """
    return detect(text_raw)


def prepare_resources(lang: str, cfg: PreprocessConfig):
    """Prepare language-specific resources.
    Inputs: lang (ISO), cfg
    Outputs: (stopwords set, SnowballStemmer, spacy.Language)
    """
    stop_set = _stopwords_for_lang(lang)
    stemmer = _snowball_for_lang(lang)
    nlp = _load_spacy_model_for_lang(lang, cfg)
    return stop_set, stemmer, nlp


def spacy_analyze(text_clean: str, cfg: PreprocessConfig, nlp):
    """Run spaCy on cleaned text and extract tokens, lemmas, POS, NER, and offsets.
    Inputs: cleaned text, cfg, spaCy model
    Outputs: (tokens_with_offsets, lemmas, pos_tags, entities)
    - tokens_with_offsets: List[Tuple[token_text, start, end]] in cleaned text coordinates
    - lemmas: List[str]
    - pos_tags: List[str]
    - entities: List[Dict[str, Any]] with keys text, label, start, end
    """
    tokens_with_offsets: List[Tuple[str, int, int]] = []
    lemmas: List[str] = []
    pos_tags: List[str] = []
    entities: List[Dict[str, Any]] = []

    doc = nlp(text_clean)
    for tok in doc:
        if tok.is_space:
            continue
        if cfg.remove_punct and tok.is_punct:
            continue
        if not cfg.keep_numbers and tok.like_num:
            continue
        tokens_with_offsets.append((tok.text, tok.idx, tok.idx + len(tok.text)))
        lemmas.append(tok.lemma_ if tok.lemma_ else tok.text)
        pos_tags.append(tok.pos_)

    for ent in doc.ents:
        entities.append({
            "text": ent.text,
            "label": ent.label_,
            "start": ent.start_char,
            "end": ent.end_char,
        })

    return tokens_with_offsets, lemmas, pos_tags, entities


def normalize_numbers_for_lists(tokens: List[str], lemmas: List[str], enable: bool):
    """Normalize numeric tokens/lemmas if enabled.
    Inputs: tokens, lemmas, enable flag
    Outputs: (tokens_norm, lemmas_norm)
    """
    if not enable:
        return tokens, lemmas

    def _norm_num(tok: str) -> str:
        if re.fullmatch(r"\d[\d,\.]*", tok):
            return tok.replace(",", "")
        return tok

    return [_norm_num(t) for t in tokens], [_norm_num(lemma) for lemma in lemmas]


def filter_stopwords(tokens: List[str], stop_set: set) -> List[str]:
    """Remove stopwords from a token list.
    Inputs: tokens, stopword set
    Outputs: filtered tokens
    """
    return [t for t in tokens if t not in stop_set]


def stem_token_list(tokens: List[str], stemmer: SnowballStemmer) -> List[str]:
    """Apply stemming to a token list.
    Inputs: tokens, SnowballStemmer
    Outputs: stems
    """
    return [stemmer.stem(t) for t in tokens]


def process_article(row: Dict[str, Any], cfg: PreprocessConfig) -> Optional[Dict[str, Any]]:
    """Process a single JSON row into a normalized NLP record.
    Inputs: row (expects 'url', 'title', 'text'), cfg
    Outputs: dict record or None if text is empty
    """
    url = row.get("url")
    title = (row.get("title") or "").strip()
    text_raw = row.get("text") or ""
    # Append categories to the end of the raw text so they are considered in matching downstream
    categories = row.get("categories") or []
    if isinstance(categories, list) and categories:
        categories_tail = " ".join([str(c) for c in categories if c])
        if categories_tail:
            text_raw = f"{text_raw} \n\n Categories: {categories_tail}"
    if not text_raw:
        return None

    lang = detect_language(text_raw)
    text_clean = basic_clean(text_raw, lower=cfg.lower, deaccent_flag=cfg.deaccent, cfg=cfg)

    stop_set, stemmer, nlp = prepare_resources(lang, cfg)

    tokens_with_offsets, lemmas, pos_tags, entities = spacy_analyze(text_clean, cfg, nlp)

    # Build base tokens list
    tokens = [t for (t, _, _) in tokens_with_offsets]

    # Normalize numbers
    tokens, lemmas = normalize_numbers_for_lists(tokens, lemmas, cfg.normalize_numbers)

    # Acronyms
    tokens = _apply_acronym_whitelist(tokens, cfg.acronyms_whitelist)

    # Stopwords and stemming
    # Build a keep mask aligned with tokens so we can filter lemmas consistently
    keep_mask = [t not in stop_set for t in tokens]
    tokens_nostop = [tok for tok, keep in zip(tokens, keep_mask) if keep]
    # Make lemmas based on tokens_nostop (stopword-removed)
    lemmas = [lem for lem, keep in zip(lemmas, keep_mask) if keep]
    stems = stem_token_list(tokens_nostop, stemmer)

    record: Dict[str, Any] = {
        "url": url,
        "title": title,
        "lang": lang,
        "text_raw": text_raw,
        "text_clean": text_clean,
        "categories": categories if isinstance(categories, list) else [],
        "tokens": tokens,
        "tokens_nostop": tokens_nostop,
        "lemmas": lemmas,
        "stems": stems,
        "token_offsets": [(s, e) for (_, s, e) in tokens_with_offsets],
        **({"pos": pos_tags} if pos_tags else {}),
        **({"entities": entities} if entities else {}),
        "n_tokens": len(tokens),
        "n_tokens_nostop": len(tokens_nostop),
        "n_unique_lemmas": len(set(lemmas)),
        "n_unique_stems": len(set(stems)),
    }
    return record


def preprocess_docs(cfg: PreprocessConfig) -> pd.DataFrame:
    inp = os.path.join(os.path.dirname(__file__), cfg.input_path)
    outp = os.path.join(os.path.dirname(__file__), cfg.output_path)
    outp_csv = os.path.join(os.path.dirname(__file__), cfg.output_csv_path) if cfg.output_csv_path else None
    os.makedirs(os.path.dirname(outp), exist_ok=True)

    records: List[Dict[str, Any]] = []

    docs = list(iter_jsonl(inp))

    for row in tqdm(docs, desc="Preprocessing docs"):
        record = process_article(row, cfg)
        if record is None:
            continue
        records.append(record)

    df = pd.DataFrame.from_records(records)

    # Save to Parquet
    df.to_parquet(outp, index=False)

    # Save also to CSV (serialize list/dict columns as JSON strings for readability)
    if outp_csv:
        df_csv = df.copy()
        list_like_cols = [
            "tokens",
            "tokens_nostop",
            "lemmas",
            "stems",
            "token_offsets",
            "pos",
            "entities",
        ]
        for c in list_like_cols:
            if c in df_csv.columns:
                df_csv[c] = df_csv[c].map(
                    lambda x: json.dumps(x, ensure_ascii=False)
                    if isinstance(x, (list, dict)) else x
                )
        df_csv.to_csv(outp_csv, index=False)
    return df


def main():
    cfg = PreprocessConfig()
    df = preprocess_docs(cfg)
    print("Saved Parquet:", os.path.join(os.path.dirname(__file__), cfg.output_path))
    if cfg.output_csv_path:
        print("Saved CSV:", os.path.join(os.path.dirname(__file__), cfg.output_csv_path))
    print(df[["title", "lang", "n_tokens", "n_unique_lemmas", "n_unique_stems"]].head(5))



if __name__ == "__main__":
    main()
