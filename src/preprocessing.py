import pandas as pd
import re


def preprocess_data(df):
    print("\n========== DATA PREPROCESSING ==========")

    text_columns = [
        "title",
        "company_profile",
        "description",
        "requirements",
        "benefits"
    ]

    # Handle missing text values
    for column in text_columns:
        df[column] = df[column].fillna("").astype(str)

    # Combine relevant job information
    df["combined_text"] = df[text_columns].agg(" ".join, axis=1)

    # Convert text to lowercase
    df["combined_text"] = df["combined_text"].str.lower()

    # Remove special characters and numbers
    df["combined_text"] = df["combined_text"].apply(
        lambda text: re.sub(r"[^a-z\s]", " ", text)
    )

    # Remove extra spaces
    df["combined_text"] = df["combined_text"].apply(
        lambda text: re.sub(r"\s+", " ", text).strip()
    )

    print("Missing text values handled.")
    print("Job description fields combined.")
    print("Text converted to lowercase.")
    print("Special characters removed.")
    print("\nSample Preprocessed Text:")
    print(df["combined_text"].iloc[0][:500])
    print("\nPreprocessing completed successfully!")

    return df