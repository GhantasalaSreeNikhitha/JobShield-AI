"""Build deployment artifacts for the Fake Job Detection website.

This does NOT run GA/PSO/SA/BO again. It fits the already-selected GA
Logistic Regression configuration on the full labelled dataset for deployment.
The reported test metrics remain the results of the original held-out test.
"""
from pathlib import Path
import re
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "fake_job_postings.csv"
MODEL_PATH = BASE_DIR / "job_model.pkl"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"

TEXT_COLUMNS = ["title", "company_profile", "description", "requirements", "benefits"]
GA_C = 23.28813041338331
GA_FAKE_WEIGHT = 1.9239016864420329


def clean_text(value: object) -> str:
    text = str(value or "").lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_PATH.name}. Put export_model.py in the same folder as the dataset."
        )

    df = pd.read_csv(DATA_PATH)
    required = TEXT_COLUMNS + ["fraudulent"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    for column in TEXT_COLUMNS:
        df[column] = df[column].fillna("").astype(str)

    combined_text = df[TEXT_COLUMNS].agg(" ".join, axis=1).map(clean_text)
    labels = pd.to_numeric(df["fraudulent"], errors="raise").astype(int)

    vectorizer = TfidfVectorizer(
        max_features=10000,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
    )
    features = vectorizer.fit_transform(combined_text)

    model = LogisticRegression(
        C=GA_C,
        class_weight={0: 1.0, 1: GA_FAKE_WEIGHT},
        max_iter=2000,
        solver="liblinear",
        random_state=42,
    )
    model.fit(features, labels)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    print("\nDeployment model created successfully.")
    print(f"Rows used for deployment fit: {len(df)}")
    print(f"TF-IDF feature count: {features.shape[1]}")
    print(f"Selected GA configuration: C={GA_C:.6f}, fake-class weight={GA_FAKE_WEIGHT:.6f}")
    print(f"Saved: {MODEL_PATH.name}")
    print(f"Saved: {VECTORIZER_PATH.name}")
    print("Note: this fits the selected configuration; it does not rerun any optimizer.")


if __name__ == "__main__":
    main()
