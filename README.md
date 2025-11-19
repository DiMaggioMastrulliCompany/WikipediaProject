# Wikipedia Project - IR

## Overview

The project implements a recommendation system that analyzes Wikipedia articles and generates personalized recommendations based on content similarity and lemma analysis.

The report of the project is `IR_Wikipedia_project.pdf`.

## Recommendation Examples

Check the **`demo_recommendations.ipynb`** Jupyter notebook for detailed examples of the recommendation system in action, including demonstrations of how recommendations are generated and evaluated.

## Requirements

The project depends on the following Python packages (see `requirements.txt`):

- pandas
- numpy
- scikit-learn
- matplotlib
- nltk
- spacy
- tqdm
- unidecode
- langdetect
- scrapy
- jupyter


## Project Structure

- `wikipedia_articles_structured.jsonl`: Structured Wikipedia article data
- `stopwords_custom.txt`: Custom stopwords for text processing
- `processed/`: Output directory containing:
  - Corpus overview and statistics
  - Top terms, lemmas, and bigrams
  - Recommendation examples and similarity data

## Getting Started

1. Install dependencies from `requirements.txt`
2. Review the `demo_recommendations.ipynb` notebook for usage examples
3. Use `recommend.py` to generate recommendations based on user articles
