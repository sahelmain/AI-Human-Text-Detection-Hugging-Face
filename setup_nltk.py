"""Optionally install the NLP data used in the statistics view."""

import nltk


def setup_nltk():
    for package in ["punkt", "punkt_tab", "stopwords", "wordnet", "vader_lexicon"]:
        nltk.download(package, raise_on_error=True)


if __name__ == "__main__":
    setup_nltk()
