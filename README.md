# JobShield AI

An explainable fake job posting detection project using TF-IDF, Logistic Regression,
Linear SVM, and hyperparameter optimization with GA, PSO, SA, and Bayesian Optimization.

## Repository structure
- `src/` — training, preprocessing, optimization, analysis, and visualization scripts
- `website/` — Flask application source code
- `results/` — approved experiment result CSV files
- `visualizations/` — approved charts and figures

## Setup
1. Use Python 3.10 or newer.
2. Install dependencies: `pip install -r requirements.txt`.
3. Obtain the dataset from its original source and follow its licence and usage terms.

## Dataset and model artifacts
The raw dataset, trained model files, fitted vectorizer, prediction history, credentials,
and private user submissions are intentionally excluded.

## Results
Keep validation metrics separate from held-out test metrics. Add only reviewed result files
and figures to their corresponding folders.

## Limitations
Experimental benchmark results do not guarantee real-world detection performance.
Predictions and rule-based indicators should not be treated as proof that a posting is genuine
or fraudulent.
