import os
import joblib

MODEL_PATH = os.path.join("model", "sentiment_model.pkl")


def route_by_sentiment(sentiment: str) -> str:
    if sentiment == "negative":
        return "СРОЧНАЯ ОЧЕРЕДЬ ПОДДЕРЖКИ"
    elif sentiment == "neutral":
        return "СТАНДАРТНАЯ ОЧЕРЕДЬ"
    else:
        return "ОТЗЫВЫ И АНАЛИТИКА"


def main():
    model = joblib.load(MODEL_PATH)
    print("=== MODEL LOADED ===")

    while True:
        text = input("\nВведите отзыв (или 'exit'): ").strip()
        if text.lower() == "exit":
            break

        sentiment = model.predict([text])[0]
        route = route_by_sentiment(sentiment)

        print("Тональность:", sentiment)
        print("Маршрутизация:", route)


if __name__ == "__main__":
    main()