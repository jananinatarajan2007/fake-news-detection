from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# Sample training data
news = [
    "Government announces new education policy",
    "Aliens landed in Chennai yesterday",
    "New technology improves healthcare",
    "http://127.0.0.1:5000"
]

labels = [1, 0, 1, 0]  # 1 = Real, 0 = Fake

# Train model
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(news)

model = LogisticRegression()
model.fit(X, labels)


@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    user_text = ""

    if request.method == "POST":
        user_text = request.form["news"]

        input_data = vectorizer.transform([user_text])
        prediction = model.predict(input_data)

        if prediction[0] == 1:
            result = "Real News ✅"
        else:
            result = "Fake News ❌"

    return render_template(
        "index.html",
        result=result,
        user_text=user_text
    )


if __name__ == "__main__":
    app.run(debug=True)