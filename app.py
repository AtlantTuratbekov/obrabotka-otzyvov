from flask import Flask, render_template, request
import joblib
import os

app = Flask(__name__)

MODEL_PATH = os.path.join("model", "sentiment_model.pkl")
model = joblib.load(MODEL_PATH)

def route_by_sentiment(sentiment):
    if sentiment == "negative":
        return "СРОЧНАЯ ОЧЕРЕДЬ ПОДДЕРЖКИ"
    elif sentiment == "neutral":
        return "СТАНДАРТНАЯ ОЧЕРЕДЬ"
    else:
        return "ОТЗЫВЫ И АНАЛИТИКА"

@app.route("/", methods=["GET", "POST"])
def index():
    sentiment = None
    route = None
    text = ""

    if request.method == "POST":
        text = request.form["text"]
        proba = model.predict_proba([text])[0]
        classes = model.classes_

        confidence = round(max(proba) * 100, 1)
        sentiment = classes[proba.argmax()]
        route = route_by_sentiment(sentiment)

    return render_template(
        "index.html",
        sentiment=sentiment,
        route=route,
        text=text
    )

if __name__ == "__main__":
    app.run(debug=True)