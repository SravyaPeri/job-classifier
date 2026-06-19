"""Feature extraction: word-level and character-level TF-IDF vectorizers."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from src.utils.logging import get_logger

log = get_logger(__name__)


def build_feature_extractor() -> FeatureUnion:
    word_tfidf = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),       # unigrams and bigrams
        max_features=15_000,
        sublinear_tf=True,
        min_df=2,                 # ignore terms appearing in <2 documents
        max_df=0.95,              # ignore terms appearing in >95% of documents
        strip_accents="unicode",
        token_pattern=r"(?u)\b[a-z_][a-z_]+\b",  # include underscore for normalized signals
    )

    char_tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),       # 3 to 5 character n-grams
        max_features=5_000,
        sublinear_tf=True,
        min_df=2,
        max_df=0.95,
        strip_accents="unicode",
    )

    extractor = FeatureUnion(
        transformer_list=[
            ("word_tfidf", word_tfidf),
            ("char_tfidf", char_tfidf),
        ],
        n_jobs=1,  # parallel processing, set to -1 to use all CPUs
    )

    log.debug(
        "feature_extractor_built",
        word_max_features=15_000,
        char_max_features=5_000,
        word_ngram_range=(1, 2),
        char_ngram_range=(3, 5),
    )

    return extractor
