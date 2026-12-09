from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from pipeline.config import (
    SEED,
    C,
    MAX_ITER,
    BASELINE_NGRAM_RANGE,
    CANDIDATE_NGRAM_RANGE
)

def create_baseline():
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=BASELINE_NGRAM_RANGE)),
        ("classifier", LogisticRegression(C=C, random_state=SEED, max_iter=MAX_ITER))
    ])

    return model

def create_candidate():
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=CANDIDATE_NGRAM_RANGE)),
        ("classifier", LogisticRegression(C=C, random_state=SEED, max_iter=MAX_ITER))
    ])

    return model

def train_model(model, train):
    X_train = train["text"]
    y_train = train["label"]

    model.fit(X_train, y_train)

    return model