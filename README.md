# Fake Review Detection

Fake Review Detection is a machine learning project that classifies product reviews as genuine or fake. It uses TF-IDF text features and classical ML models, then serves predictions through a Flask API.

## Highlights

- Product review classification using natural language preprocessing.
- TF-IDF vectorization for review text.
- Logistic Regression training pipeline.
- Evaluation script comparing Logistic Regression, Naive Bayes, and SVM.
- Flask API endpoint for real-time prediction.
- Pretrained model and vectorizer files included for quick local testing.

## Tech Stack

| Area | Tools |
| --- | --- |
| Language | Python |
| ML | scikit-learn |
| Data | pandas, CSV dataset |
| Model storage | joblib |
| API | Flask |
| Frontend | HTML, CSS templates |

## Project Structure

```text
FakeReviewDetection/
├── backend/
│   ├── app.py                    # Flask prediction API
│   ├── model.py                  # Training script
│   ├── evaluate.py               # Model comparison script
│   ├── fake_review_model.pkl     # Saved classifier
│   ├── tfidf_vectorizer.pkl      # Saved vectorizer
│   ├── templates/index.html
│   └── static/style.css
├── dataset/
│   └── reviews.csv               # Review dataset
└── README.md
```

## Dataset Format

The dataset should contain review text and labels:

| Column | Description |
| --- | --- |
| `review` | Product review text |
| `label` | Review class label |

## Getting Started

### Prerequisites

- Python 3.9+

### Installation

```bash
git clone https://github.com/rs9313399-dot/FakeReviewDetection.git
cd FakeReviewDetection
python -m venv .venv
.venv\Scripts\activate
pip install flask pandas scikit-learn joblib
```

For macOS/Linux:

```bash
source .venv/bin/activate
```

## Train the Model

```bash
cd backend
python model.py
```

This trains the classifier and writes model artifacts such as:

```text
fake_review_model.pkl
tfidf_vectorizer.pkl
```

## Evaluate Models

```bash
python evaluate.py
```

The evaluation script compares common text classification models using accuracy, precision, recall, and F1 score.

## Run the App

```bash
python app.py
```

The Flask app starts on:

```text
http://127.0.0.1:5001
```

## Prediction Endpoint

| Method | Endpoint | Body | Purpose |
| --- | --- | --- | --- |
| `POST` | `/predict` | `{ "review": "text here" }` | Return `Fake Review` or `Genuine Review` |

## Author

Built by [Ratnesh Singh](https://github.com/rs9313399-dot).

