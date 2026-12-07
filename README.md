# 🛡️ JobShield AI
### Explainable Fake Job Posting Detection Using Machine Learning and Metaheuristic Optimization

JobShield AI is a machine learning-based project designed to identify potentially fraudulent job postings through textual analysis, classification models, and hyperparameter optimization algorithms.

The project investigates how metaheuristic optimization techniques can improve the performance of Logistic Regression in detecting fraudulent job advertisements.

---

## 🎯 Project Objectives

- Detect potentially fraudulent job postings using machine learning.
- Apply TF-IDF to transform job descriptions into numerical features.
- Compare traditional classification models with optimization-based Logistic Regression.
- Investigate Genetic Algorithm, Particle Swarm Optimization, Simulated Annealing, and Bayesian Optimization.
- Provide interpretable prediction indicators through a Flask-based web application.

## ✨ Key Features

- Text preprocessing and feature extraction using TF-IDF.
- Baseline Logistic Regression and Linear SVM classification.
- Hyperparameter optimization using four optimization techniques.
- Comparative model evaluation.
- Confusion matrix and convergence visualizations.
- Flask-based job posting analysis interface.
- Rule-based suspicious phrase indicators and prediction explanations.
- Downloadable PDF analysis reports.

## 🧠 Methodology

The project follows this workflow:

1. **Dataset preparation:** Load and preprocess job posting information.
2. **Text preprocessing:** Handle missing text fields, combine relevant job information, convert text to lowercase, and remove special characters and numbers.
3. **Feature extraction:** Apply TF-IDF with a maximum of 10,000 features and unigram/bigram representations.
4. **Data splitting:** Use stratified training, validation, and testing sets in a 60:20:20 ratio.
5. **Baseline modelling:** Train Logistic Regression and Linear SVM classifiers.
6. **Hyperparameter optimization:** Optimize Logistic Regression parameters using GA, PSO, SA, and Bayesian Optimization.
7. **Evaluation:** Compare models using accuracy, precision, recall, F1-score, and confusion matrices.

## ⚙️ Optimization Algorithms

| Algorithm | Description |
|---|---|
| Genetic Algorithm (GA) | Uses selection, crossover, and mutation to search for suitable hyperparameters. |
| Particle Swarm Optimization (PSO) | Uses particle-based search to identify promising parameter combinations. |
| Simulated Annealing (SA) | Explores parameter combinations using a temperature-based acceptance strategy. |
| Bayesian Optimization (BO) | Uses a Gaussian Process surrogate model and Expected Improvement to guide the search. |

Each optimization algorithm uses 40 model evaluations, with validation F1-score as the optimization objective.

## 📊 Experimental Results
| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Baseline Logistic Regression | 97.76% | 71.23% | 90.17% | 79.59% |
| Linear SVM | 98.52% | 83.71% | 86.13% | 84.90% |
| Genetic Algorithm (GA) | 98.83% | 95.17% | 79.77% | 86.79% |
| Particle Swarm Optimization (PSO) | 98.77% | 93.29% | 80.35% | 86.34% |
| Simulated Annealing (SA) | 98.77% | 93.88% | 79.77% | 86.25% |
| Bayesian Optimization (BO) | 98.77% | 93.29% | 80.35% | 86.34% |

## 📊 Model Visualizations

### 1. Model Performance Comparison
![Model Performance](visualizations/model_performance_comparison.png)

### 2. Confusion Matrix Heatmaps
![Confusion Matrices](visualizations/confusion_matrix_heatmaps.png)

### 3. Optimization Convergence
![Convergence Graph](visualizations/convergence_graph.png)

### 4. Precision–Recall Comparison
![Precision Recall](visualizations/precision_recall_comparison.png)

### 5. Validation F1 Comparison
![Validation F1](visualizations/validation_f1_comparison.png)
