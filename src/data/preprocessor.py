"""Text preprocessing pipeline for job descriptions."""

import re
import unicodedata

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from src.utils.logging import get_logger

log = get_logger(__name__)

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_PATTERN = re.compile(r"\S+@\S+\.\S+")
_SALARY_PATTERN = re.compile(r"\$[\d,]+(?:\s*[-–]\s*\$[\d,]+)?(?:\s*(?:per|/)\s*(?:year|yr|hour|hr|k))?", re.IGNORECASE)
_PUNCTUATION_PATTERN = re.compile(r"[^\w\s]")
_WHITESPACE_PATTERN = re.compile(r"\s+")
_NUMBER_PATTERN = re.compile(r"\b\d+\b")

# Seniority-indicating keywords that should NOT be stripped, these are
# features, not noise. We keep them but normalize their forms.
_SENIORITY_SIGNALS = {
    "entry level": "entry_level",
    "entry-level": "entry_level",
    "junior": "junior",
    "jr.": "junior",
    "mid level": "mid_level",
    "mid-level": "mid_level",
    "intermediate": "intermediate",
    "senior": "senior",
    "sr.": "senior",
    "staff": "staff",
    "principal": "principal",
    "lead": "lead",
    "1-2 years": "one_to_two_years",
    "1 to 2 years": "one_to_two_years",
    "2-3 years": "two_to_three_years",
    "3-5 years": "three_to_five_years",
    "5+ years": "five_plus_years",
    "7+ years": "seven_plus_years",
    "10+ years": "ten_plus_years",
}

# Stopwords relevant to job descriptions, shorter list than NLTK's
# because domain-specific terms like "work", "team", "build" are informative
_STOPWORDS = frozenset([
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might", "shall",
    "this", "that", "these", "those", "it", "its", "we", "our",
    "you", "your", "they", "their", "as", "if", "not", "no",
    "equal", "opportunity", "employer", "eeo", "eeoc",
])


class JobDescriptionPreprocessor(BaseEstimator, TransformerMixin):
    """
    Transforms raw job description text into clean, normalized strings
    suitable for TF-IDF vectorization.

    Fits into sklearn Pipelines as a standard transformer:
        pipeline = Pipeline([
            ("preprocess", JobDescriptionPreprocessor()),
            ("tfidf", TfidfVectorizer()),
            ("clf", LogisticRegression()),
        ])

    Parameters
    ----------
    preserve_seniority_signals : bool
        If True, normalizes seniority keywords (e.g., "sr." → "senior")
        before other cleaning steps. Default: True.
    remove_numbers : bool
        If True, strips standalone numbers. Experience ranges like "5+ years"
        are captured by seniority signal normalization first. Default: True.
    min_token_length : int
        Tokens shorter than this are dropped after cleaning. Default: 2.
    """

    def __init__(
        self,
        preserve_seniority_signals: bool = True,
        remove_numbers: bool = True,
        min_token_length: int = 2,
    ):
        self.preserve_seniority_signals = preserve_seniority_signals
        self.remove_numbers = remove_numbers
        self.min_token_length = min_token_length

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None) -> list[str]:
        """
        Clean and normalize each document in X.

        Parameters
        ----------
        X : iterable of str
            Raw job description texts.

        Returns
        -------
        list[str]
            Cleaned texts in the same order as input.
        """
        return [self._clean_single(text) for text in X]

    def _clean_single(self, text: str) -> str:
        """Apply the full cleaning pipeline to one document."""
        if not isinstance(text, str) or not text.strip():
            return ""

        # Unicode normalization
        text = unicodedata.normalize("NFKD", text)
        text = text.encode("ascii", "ignore").decode("ascii")

        text = text.lower()

        # Normalize seniority signals BEFORE stripping anything, these
        # are the most important features for our classification task
        if self.preserve_seniority_signals:
            text = self._normalize_seniority_signals(text)

        # Remove noise that carries no classification signal
        text = _URL_PATTERN.sub(" ", text)
        text = _EMAIL_PATTERN.sub(" ", text)
        text = _SALARY_PATTERN.sub(" ", text)

        # Remove punctuation (keep underscores, used in normalized signals)
        text = re.sub(r"[^\w\s_]", " ", text)

        if self.remove_numbers:
            text = _NUMBER_PATTERN.sub(" ", text)

        tokens = _WHITESPACE_PATTERN.split(text)
        tokens = [
            t for t in tokens
            if t and t not in _STOPWORDS and len(t) >= self.min_token_length
        ]

        return " ".join(tokens)

    @staticmethod
    def _normalize_seniority_signals(text: str) -> str:
        """
        Replace multi-word seniority phrases with underscore-joined tokens
        so they survive tokenization as a single feature.

        e.g., "5+ years of experience" → "five_plus_years of experience"
        """
        for phrase, replacement in _SENIORITY_SIGNALS.items():
            text = text.replace(phrase, replacement)
        return text

    def get_feature_names_out(self) -> np.ndarray:
        return np.array(["preprocessed_text"])
