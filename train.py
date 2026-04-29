import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
import joblib


def main():
    print("=== TRAINING STARTED ===")

    # Пути к данным и модели
    data_path = os.path.join("data", "reviews.csv")
    model_path = os.path.join("model", "sentiment_model.pkl")

    # Загружаем данные
    data = pd.read_csv(data_path)

    X = data["text"].astype(str)
    y = data["label"].astype(str)

    # Делим данные
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Пайплайн: TF-IDF + Naive Bayes
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", MultinomialNB())
    ])

    # Обучение
    model.fit(X_train, y_train)

    # Проверка качества
    y_pred = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    # Сохраняем модель
    os.makedirs("model", exist_ok=True)
    joblib.dump(model, model_path)

    print("Model saved to:", model_path)
    print("=== TRAINING FINISHED ===")


if __name__ == "__main__":
    main()