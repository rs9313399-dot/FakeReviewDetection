
from flask import Flask, request, jsonify, render_template
import joblib

app = Flask(__name__)

model = joblib.load("fake_review_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    review = data["review"]

    review_vec = vectorizer.transform([review])
    prediction = model.predict(review_vec)[0]

    result = "Genuine Review" if prediction == 0 else "Fake Review"
    return jsonify({"prediction": result})

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5001)

