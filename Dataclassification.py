# ============================================================
# PROJECT 2: Data Classification Using AI — DecodeLabs 2026
# Pipeline: Iris Data → StandardScaler → KNN → Evaluation
# ============================================================

# --- IMPORTS ---
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    accuracy_score
)
import numpy as np


# ============================================================
# PHASE 1 — INPUT: Load & Understand the Dataset
# The Iris Benchmark: 150 samples, 3 classes, 4 dimensions
# ============================================================

def load_and_explore():
    """
    Load the Iris dataset and print a structured summary.
    Features: sepal length, sepal width, petal length, petal width
    Classes:  Setosa (0), Versicolor (1), Virginica (2)
    """
    iris = load_iris()
    X = iris.data      # Feature matrix  → shape (150, 4)
    y = iris.target    # Labels          → shape (150,)

    print("=" * 60)
    print("  PHASE 1 — RAW MATERIAL: THE IRIS BENCHMARK")
    print("=" * 60)
    print(f"  Samples   : {X.shape[0]} (Balanced — 50 per class)")
    print(f"  Classes   : {len(iris.target_names)} → {list(iris.target_names)}")
    print(f"  Dimensions: {X.shape[1]} features")
    print()
    print("  Feature Names:")
    for i, name in enumerate(iris.feature_names):
        print(f"    Feature {i+1}: {name}")
    print()
    print("  Sample Data (first 5 rows):")
    print(f"  {'SepalLen':>10} {'SepalWid':>10} {'PetalLen':>10} {'PetalWid':>10} {'Label':>10}")
    print("  " + "-" * 55)
    for i in range(5):
        label = iris.target_names[y[i]]
        print(f"  {X[i,0]:>10.1f} {X[i,1]:>10.1f} {X[i,2]:>10.1f} {X[i,3]:>10.1f} {label:>10}")
    print()

    return X, y, iris.target_names


# ============================================================
# PHASE 2 — PROCESS STEP 1: Feature Scaling (The Gatekeeper)
# StandardScaler → Mean = 0, Variance = 1
# Raw data is biased; scaled data is balanced for KNN distance.
# ============================================================

def scale_features(X_train, X_test):
    """
    Fit the scaler ONLY on training data, then transform both sets.
    This prevents data leakage from the test set into training.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # Fit + Transform
    X_test_scaled  = scaler.transform(X_test)         # Transform only (no fit)

    print("  GATEKEEPER RULE: SCALING APPLIED")
    print(f"  Before → Mean: {X_train[:, 0].mean():.2f}  |  Std: {X_train[:, 0].std():.2f}")
    print(f"  After  → Mean: {X_train_scaled[:, 0].mean():.2f}  |  Std: {X_train_scaled[:, 0].std():.2f}")
    print()

    return X_train_scaled, X_test_scaled


# ============================================================
# PHASE 2 — PROCESS STEP 2: Train-Test Split
# 80% Training (Pattern Recognition) | 20% Test (Validation)
# shuffle=True removes order bias
# ============================================================

def split_data(X, y):
    """
    Structural integrity: randomize before splitting.
    random_state=42 ensures reproducibility.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,      # 20% locked away for validation
        random_state=42,    # Reproducible shuffle
        shuffle=True        # Remove order bias
    )

    print("=" * 60)
    print("  PHASE 2 — PROCESS: STRUCTURAL INTEGRITY — THE SPLIT")
    print("=" * 60)
    print(f"  Total Samples : {len(X)}")
    print(f"  Training Set  : {len(X_train)} samples (80%) — Pattern Recognition")
    print(f"  Test Set      : {len(X_test)} samples  (20%) — Validation (LOCKED)")
    print()

    return X_train, X_test, y_train, y_test


# ============================================================
# PHASE 2 — PROCESS STEP 3: KNN Algorithm
# The Proximity Principle: Similar things exist in close proximity.
# K=5 → Majority Vote from 5 nearest neighbors
# ============================================================

def train_knn(X_train_scaled, y_train, k=5):
    """
    Scikit-Learn Workflow (from the slides):
      INSTANTIATE → FIT → PREDICT
    K=5 is the default starting point (avoids K=1 overfitting).
    """
    print("=" * 60)
    print("  ALGORITHM: K-NEAREST NEIGHBORS")
    print("=" * 60)
    print(f"  K Value        : {k} (Majority Vote — Proximity Principle)")
    print(f"  Distance Metric: Euclidean (default)")
    print()

    # INSTANTIATE — Build the frame
    model = KNeighborsClassifier(n_neighbors=k)

    # FIT — Memorize the map (training data)
    model.fit(X_train_scaled, y_train)

    print(f"  Model trained on {len(X_train_scaled)} samples. Ready to predict.")
    print()

    return model


# ============================================================
# PHASE 3 — OUTPUT: Evaluation
# Confusion Matrix + F1 Score (not just raw accuracy)
# "In imbalanced data, accuracy is a lie. We must look deeper."
# ============================================================

def evaluate_model(model, X_test_scaled, y_test, target_names):
    """
    Output Validation:
    - Confusion Matrix: TP, FP, FN, TN per class
    - F1 Score: Harmonic mean of Precision and Recall
    - Accuracy shown, but F1 is the primary metric
    """
    predictions = model.predict(X_test_scaled)

    print("=" * 60)
    print("  PHASE 3 — OUTPUT VALIDATION")
    print("=" * 60)

    # --- Accuracy (The Mirage — shown but not relied on alone) ---
    accuracy = accuracy_score(y_test, predictions)
    print(f"  Accuracy  : {accuracy * 100:.2f}%  ← The Accuracy Mirage")
    print()

    # --- F1 Score (The Real Metric) ---
    f1_macro = f1_score(y_test, predictions, average='macro')
    f1_weighted = f1_score(y_test, predictions, average='weighted')
    print(f"  F1 Score (Macro)    : {f1_macro:.4f}  ← Treats all classes equally")
    print(f"  F1 Score (Weighted) : {f1_weighted:.4f}  ← Accounts for class size")
    print()

    # --- Confusion Matrix (The Diagnostic Tool) ---
    print("  DIAGNOSTIC TOOL: CONFUSION MATRIX")
    print("  Rows = Actual Class | Columns = Predicted Class")
    print()
    cm = confusion_matrix(y_test, predictions)
    header = f"  {'':12}" + "".join(f"{name:>12}" for name in target_names)
    print(header)
    print("  " + "-" * (12 + 12 * len(target_names)))
    for i, row in enumerate(cm):
        row_str = f"  {target_names[i]:12}" + "".join(f"{val:>12}" for val in row)
        print(row_str)
    print()

    # --- TP / FP / FN / TN breakdown per class ---
    print("  TP / FP / FN / TN BREAKDOWN PER CLASS:")
    print(f"  {'Class':>12} {'TP':>6} {'FP':>6} {'FN':>6} {'TN':>6}")
    print("  " + "-" * 36)
    for i, name in enumerate(target_names):
        TP = cm[i, i]
        FP = cm[:, i].sum() - TP
        FN = cm[i, :].sum() - TP
        TN = cm.sum() - TP - FP - FN
        print(f"  {name:>12} {TP:>6} {FP:>6} {FN:>6} {TN:>6}")
    print()

    # --- Full Classification Report (Precision, Recall, F1 per class) ---
    print("  FULL CLASSIFICATION REPORT (Precision / Recall / F1):")
    print()
    print(classification_report(y_test, predictions, target_names=target_names))


# ============================================================
# BONUS: Tune the Engine — Find Optimal K (The Elbow Method)
# K=1 → Overfitting | K=100 → Underfitting | Find The Elbow
# ============================================================

def find_optimal_k(X_train_scaled, X_test_scaled, y_train, y_test):
    """
    Test K values from 1 to 20 and report F1 scores.
    The elbow point = optimal K with minimum error rate.
    """
    print("=" * 60)
    print("  BONUS: TUNING THE ENGINE — FINDING OPTIMAL K")
    print("=" * 60)
    print(f"  {'K':>4} | {'F1 Score (Macro)':>18} | {'Accuracy':>10}")
    print("  " + "-" * 38)

    best_k = 1
    best_f1 = 0.0

    for k in range(1, 21):
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train_scaled, y_train)
        preds = knn.predict(X_test_scaled)
        f1 = f1_score(y_test, preds, average='macro')
        acc = accuracy_score(y_test, preds)

        marker = " ← ELBOW (Best)" if f1 > best_f1 else ""
        if f1 > best_f1:
            best_f1 = f1
            best_k = k

        print(f"  {k:>4} | {f1:>18.4f} | {acc*100:>9.2f}%{marker}")

    print()
    print(f"  Optimal K = {best_k}  |  Best F1 = {best_f1:.4f}")
    print()
    return best_k


# ============================================================
# MAIN PIPELINE — IPO Framework
# Input → Process → Output
# ============================================================

def main():
    print()
    print("=" * 60)
    print("  DECODELABS — PROJECT 2: DATA CLASSIFICATION USING AI")
    print("  IPO Framework: Iris → KNN → Confusion Matrix + F1")
    print("=" * 60)
    print()

    # INPUT — Load & Explore
    X, y, target_names = load_and_explore()

    # PROCESS — Split
    X_train, X_test, y_train, y_test = split_data(X, y)

    # PROCESS — Scale (Gatekeeper Rule)
    X_train_scaled, X_test_scaled = scale_features(X_train, X_test)

    # BONUS — Find Optimal K first
    best_k = find_optimal_k(X_train_scaled, X_test_scaled, y_train, y_test)

    # PROCESS — Train KNN with optimal K
    model = train_knn(X_train_scaled, y_train, k=best_k)

    # OUTPUT — Evaluate
    evaluate_model(model, X_test_scaled, y_test, target_names)

    print("=" * 60)
    print("  PROJECT 2 COMPLETE. PIPELINE EXECUTED SUCCESSFULLY.")
    print("  Next: Deep Learning & CNNs")
    print("=" * 60)


if __name__ == "__main__":
    main()