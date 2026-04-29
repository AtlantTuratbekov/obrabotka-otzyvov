import os
import re
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score


DATA_PATH = os.path.join("data", "reviews.csv")
MODEL_PATH = os.path.join("model", "sentiment_model.pkl")


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def train_and_evaluate(model, X_train, X_test, y_train, y_test, name):
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    print(f"\n===== {name} =====")
    print("Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))


def main():
    print("=== TRAINING v2 STARTED ===")

    data = pd.read_csv(DATA_PATH)
    data["text"] = data["text"].astype(str).apply(clean_text)
    data["label"] = data["label"].astype(str)

    X = data["text"]
    y = data["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ===== MODEL 1: Naive Bayes =====
    nb_model = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_df=0.9,
            min_df=2
        )),
        ("clf", MultinomialNB())
    ])

    train_and_evaluate(
        nb_model, X_train, X_test, y_train, y_test, "Naive Bayes"
    )

    # ===== MODEL 2: Logistic Regression =====
    lr_model = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_df=0.9,
            min_df=2
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            n_jobs=-1
        ))
    ])

    train_and_evaluate(
        lr_model, X_train, X_test, y_train, y_test, "Logistic Regression"
    )

    # ===== SAVE BEST MODEL (LogReg) =====
    lr_model.fit(X, y)
    joblib.dump(lr_model, MODEL_PATH)

    print("\n=== BEST MODEL SAVED ===")
    print("Saved as:", MODEL_PATH)


if __name__ == "__main__":
    main()