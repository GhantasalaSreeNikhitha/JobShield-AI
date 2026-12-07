import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from preprocessing import preprocess_data

from optimization import (
    genetic_algorithm,
    particle_swarm_optimization,
    simulated_annealing,
    bayesian_optimization,
    convergence_data
)


# =====================================================
# 1. LOAD DATASET
# =====================================================

df = pd.read_csv("fake_job_postings.csv")

print("Dataset loaded successfully:", df.shape)

df = preprocess_data(df)

X = df["combined_text"]
y = df["fraudulent"]


# =====================================================
# 2. TRAIN, VALIDATION AND TEST SPLIT
# =====================================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\n========== DATA SPLIT ==========")
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))


# =====================================================
# 3. TF-IDF FEATURE EXTRACTION
# =====================================================

vectorizer = TfidfVectorizer(
    max_features=10000,
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)

y_train = y_train.reset_index(drop=True)
y_val = y_val.reset_index(drop=True)
y_test = y_test.reset_index(drop=True)

print("\n========== TF-IDF RESULTS ==========")
print("Training matrix:", X_train_tfidf.shape)
print("Validation matrix:", X_val_tfidf.shape)


# =====================================================
# 4. BASELINE LOGISTIC REGRESSION
# =====================================================

print("\n========== BASELINE LOGISTIC REGRESSION ==========")

baseline_model = LogisticRegression(
    class_weight="balanced",
    max_iter=2000,
    solver="liblinear",
    random_state=42
)

baseline_model.fit(X_train_tfidf, y_train)

baseline_val_predictions = baseline_model.predict(
    X_val_tfidf
)

baseline_val_f1 = f1_score(
    y_val,
    baseline_val_predictions,
    zero_division=0
)

print("Baseline Validation F1:", baseline_val_f1)


# =====================================================
# 5. LINEAR SVM
# =====================================================

print("\n========== LINEAR SVM ==========")

svm_model = LinearSVC(
    C=1.0,
    class_weight="balanced",
    max_iter=5000,
    random_state=42
)

svm_model.fit(X_train_tfidf, y_train)

svm_val_predictions = svm_model.predict(
    X_val_tfidf
)

svm_val_f1 = f1_score(
    y_val,
    svm_val_predictions,
    zero_division=0
)

print("Linear SVM Validation F1:", svm_val_f1)


# =====================================================
# 6. RUN OPTIMIZATION ALGORITHMS
# =====================================================

ga_c, ga_weight, ga_f1 = genetic_algorithm(
    X_train_tfidf,
    y_train,
    X_val_tfidf,
    y_val
)

pso_c, pso_weight, pso_f1 = particle_swarm_optimization(
    X_train_tfidf,
    y_train,
    X_val_tfidf,
    y_val
)

sa_c, sa_weight, sa_f1 = simulated_annealing(
    X_train_tfidf,
    y_train,
    X_val_tfidf,
    y_val
)

bo_c, bo_weight, bo_f1 = bayesian_optimization(
    X_train_tfidf,
    y_train,
    X_val_tfidf,
    y_val
)


# =====================================================
# 7. VALIDATION COMPARISON
# =====================================================

validation_results = pd.DataFrame({
    "Model": [
        "Baseline Logistic Regression",
        "Linear SVM",
        "Genetic Algorithm",
        "Particle Swarm Optimization",
        "Simulated Annealing",
        "Bayesian Optimization"
    ],

    "Validation F1": [
        baseline_val_f1,
        svm_val_f1,
        ga_f1,
        pso_f1,
        sa_f1,
        bo_f1
    ]
})

print("\n========== VALIDATION COMPARISON ==========")
print(
    validation_results.to_string(index=False)
)

validation_results.to_csv(
    "validation_results.csv",
    index=False
)


# =====================================================
# 8. FINAL DATA PREPARATION
# =====================================================

print("\n========== FINAL DATA PREPARATION ==========")

X_final_train = pd.concat(
    [X_train, X_val],
    ignore_index=True
)

y_final_train = pd.concat(
    [y_train, y_val],
    ignore_index=True
)

final_vectorizer = TfidfVectorizer(
    max_features=10000,
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2
)

X_final_train_tfidf = final_vectorizer.fit_transform(
    X_final_train
)

X_test_tfidf = final_vectorizer.transform(
    X_test
)

print("Final training matrix:", X_final_train_tfidf.shape)
print("Final testing matrix:", X_test_tfidf.shape)


# =====================================================
# 9. CREATE FINAL MODELS
# =====================================================

models = {

    "Baseline Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        solver="liblinear",
        random_state=42
    ),

    "Linear SVM": LinearSVC(
        C=1.0,
        class_weight="balanced",
        max_iter=5000,
        random_state=42
    ),

    "Genetic Algorithm": LogisticRegression(
        C=ga_c,
        class_weight={0: 1, 1: ga_weight},
        max_iter=2000,
        solver="liblinear",
        random_state=42
    ),

    "Particle Swarm Optimization": LogisticRegression(
        C=pso_c,
        class_weight={0: 1, 1: pso_weight},
        max_iter=2000,
        solver="liblinear",
        random_state=42
    ),

    "Simulated Annealing": LogisticRegression(
        C=sa_c,
        class_weight={0: 1, 1: sa_weight},
        max_iter=2000,
        solver="liblinear",
        random_state=42
    ),

    "Bayesian Optimization": LogisticRegression(
        C=bo_c,
        class_weight={0: 1, 1: bo_weight},
        max_iter=2000,
        solver="liblinear",
        random_state=42
    )
}


# =====================================================
# 10. FINAL MODEL TRAINING AND EVALUATION
# =====================================================

performance_results = []
confusion_results = []
all_predictions = {}

print("\n========== FINAL MODEL COMPARISON ==========")

for model_name, model in models.items():

    model.fit(
        X_final_train_tfidf,
        y_final_train
    )

    predictions = model.predict(
        X_test_tfidf
    )

    all_predictions[model_name] = predictions

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    performance_results.append({
        "Model": model_name,
        "Accuracy": round(accuracy * 100, 2),
        "Precision": round(precision * 100, 2),
        "Recall": round(recall * 100, 2),
        "F1 Score": round(f1 * 100, 2)
    })

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    confusion_results.append({
        "Model": model_name,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })

    print(f"\n========== {model_name} ==========")

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1 * 100, 2), "%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(cm)


# =====================================================
# 11. SAVE RESULTS
# =====================================================

performance_df = pd.DataFrame(performance_results)

confusion_df = pd.DataFrame(confusion_results)

print("\n========== PERFORMANCE SUMMARY ==========")
print(performance_df.to_string(index=False))

performance_df.to_csv(
    "optimization_results.csv",
    index=False
)

confusion_df.to_csv(
    "confusion_matrices.csv",
    index=False
)

convergence_df = pd.DataFrame({
    name: pd.Series(values)
    for name, values in convergence_data.items()
})

convergence_df.to_csv(
    "convergence_results.csv",
    index=False
)

print("\nResults saved to optimization_results.csv")
print("Validation results saved to validation_results.csv")
print("Confusion matrices saved to confusion_matrices.csv")
print("Convergence history saved to convergence_results.csv")

print("\n========== PROJECT EXECUTION COMPLETED ==========")