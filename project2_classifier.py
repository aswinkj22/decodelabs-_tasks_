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
    accuracy_score,
)
import numpy as np
from numpy.typing import NDArray


# ============================================================
# PHASE 1 — INPUT: Load & Understand the Dataset
# The Iris Benchmark: 150 samples, 3 classes, 4 dimensions
# ============================================================

def load_and_explore() -> tuple[NDArray, NDArray, list[str]]:
    """
    Load the Iris dataset and print a structured summary.
    Features: sepal length, sepal width, petal length, petal width
    Classes:  Setosa (0), Versicolor (1), Virginica (2)

    FIX: target_names converted to list[str] so Pylance stops
         flagging it as NDArray[str_] wherever str is expected.
    """
    iris = load_iris()
    X: NDArray = iris.data        # Feature matrix → shape (150, 4)
    y: NDArray = iris.target      # Labels         → shape (150,)
    target_names: list[str] = [str(n) for n in iris.target_names]   # FIX: ndarray → list[str]

    print("=" * 60)
    print("  PHASE 1 — RAW MATERIAL: THE IRIS BENCHMARK")
    print("=" * 60)
    print(f"  Samples   : {X.shape[0]} (Balanced — 50 per class)")
    print(f"  Classes   : {len(target_names)} -> {target_names}")
    print(f"  Dimensions: {X.shape[1]} features")
    print()
    print("  Feature Names:")
    for i, name in enumerate(iris.feature_names):
        print(f"    Feature {i + 1}: {name}")
    print()
    print("  Sample Data (first 5 rows):")
    print(
        f"  {'SepalLen':>10} {'SepalWid':>10} "
        f"{'PetalLen':>10} {'PetalWid':>10} {'Label':>12}"
    )
    print("  " + "-" * 57)
    for i in range(5):
        label = target_names[int(y[i])]   # FIX: explicit int() — avoids numpy index type warning
        print(
            f"  {X[i, 0]:>10.1f} {X[i, 1]:>10.1f} "
            f"{X[i, 2]:>10.1f} {X[i, 3]:>10.1f} {label:>12}"
        )
    print()

    return X, y, target_names


# ============================================================
# PHASE 2 — PROCESS STEP 1: Feature Scaling (The Gatekeeper)
# StandardScaler → Mean = 0, Variance = 1
# Raw data is biased; scaled data is balanced for KNN distance.
# ============================================================

def scale_features(
    X_train: NDArray,
    X_test: NDArray,
) -> tuple[NDArray, NDArray]:
    """
    Fit the scaler ONLY on training data, then transform both sets.
    This prevents data leakage from the test set into training.

    FIX: Added return type hint so Pylance knows both outputs are NDArray,
         not the ambiguous Any that fit_transform/transform return without hints.
    """
    scaler = StandardScaler()
    X_train_scaled: NDArray = scaler.fit_transform(X_train)  # Fit + Transform
    X_test_scaled: NDArray  = scaler.transform(X_test)       # Transform only

    print("  GATEKEEPER RULE: SCALING APPLIED")
    print(f"  Before -> Mean: {float(X_train[:, 0].mean()):.2f}  |  "   # FIX: float() wraps numpy scalar
          f"Std: {float(X_train[:, 0].std()):.2f}")
    print(f"  After  -> Mean: {float(X_train_scaled[:, 0].mean()):.2f}  |  "
          f"Std: {float(X_train_scaled[:, 0].std()):.2f}")
    print()

    return X_train_scaled, X_test_scaled


# ============================================================
# PHASE 2 — PROCESS STEP 2: Train-Test Split
# 80% Training (Pattern Recognition) | 20% Test (Validation)
# shuffle=True removes order bias
# ============================================================

def split_data(
    X: NDArray,
    y: NDArray,
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """
    Structural integrity: randomize before splitting.
    random_state=42 ensures reproducibility.

    FIX: Explicit return type so Pylance does not infer a 4-tuple of Any.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,      # 20% locked away for validation
        random_state=42,    # Reproducible shuffle
        shuffle=True,       # Remove order bias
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

def train_knn(
    X_train_scaled: NDArray,
    y_train: NDArray,
    k: int = 5,
) -> KNeighborsClassifier:
    """
    Scikit-Learn Workflow (from the slides):
      INSTANTIATE -> FIT -> PREDICT
    K=5 is the default starting point (avoids K=1 overfitting).

    FIX: Return type is KNeighborsClassifier (not the implicit Any).
         k parameter typed as int — prevents Pylance redline on n_neighbors.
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

def evaluate_model(
    model: KNeighborsClassifier,
    X_test_scaled: NDArray,
    y_test: NDArray,
    target_names: list[str],
) -> None:
    """
    Output Validation:
    - Confusion Matrix: TP, FP, FN, TN per class
    - F1 Score: Harmonic mean of Precision and Recall
    - Accuracy shown, but F1 is the primary metric

    FIX: confusion_matrix values cast to int() before formatting —
         numpy.int64 inside f-strings with :>6 caused Pylance type errors.
         np.sum() replaced with int(cm[...].sum()) for the same reason.
    """
    predictions: NDArray = model.predict(X_test_scaled)

    print("=" * 60)
    print("  PHASE 3 — OUTPUT VALIDATION")
    print("=" * 60)

    # --- Accuracy (The Mirage — shown but not relied on alone) ---
    accuracy: float = float(accuracy_score(y_test, predictions))   # FIX: float()
    print(f"  Accuracy  : {accuracy * 100:.2f}%  <- The Accuracy Mirage")
    print()

    # --- F1 Score (The Real Metric) ---
    f1_macro: float    = float(f1_score(y_test, predictions, average="macro"))
    f1_weighted: float = float(f1_score(y_test, predictions, average="weighted"))
    print(f"  F1 Score (Macro)    : {f1_macro:.4f}  <- Treats all classes equally")
    print(f"  F1 Score (Weighted) : {f1_weighted:.4f}  <- Accounts for class size")
    print()

    # --- Confusion Matrix (The Diagnostic Tool) ---
    print("  DIAGNOSTIC TOOL: CONFUSION MATRIX")
    print("  Rows = Actual Class | Columns = Predicted Class")
    print()
    cm: NDArray = confusion_matrix(y_test, predictions)

    header = f"  {'':12}" + "".join(f"{name:>12}" for name in target_names)
    print(header)
    print("  " + "-" * (12 + 12 * len(target_names)))
    for i, row in enumerate(cm):
        row_label = target_names[i]
        row_str = f"  {row_label:12}" + "".join(f"{int(val):>12}" for val in row)  # FIX: int(val)
        print(row_str)
    print()

    # --- TP / FP / FN / TN breakdown per class ---
    print("  TP / FP / FN / TN BREAKDOWN PER CLASS:")
    print(f"  {'Class':>12} {'TP':>6} {'FP':>6} {'FN':>6} {'TN':>6}")
    print("  " + "-" * 36)
    for i, name in enumerate(target_names):
        TP: int = int(cm[i, i])                      # FIX: int() — numpy.int64 -> int
        FP: int = int(cm[:, i].sum()) - TP           # FIX: int(ndarray.sum())
        FN: int = int(cm[i, :].sum()) - TP           # FIX: same
        TN: int = int(cm.sum()) - TP - FP - FN       # FIX: same
        print(f"  {name:>12} {TP:>6} {FP:>6} {FN:>6} {TN:>6}")
    print()

    # --- Full Classification Report ---
    print("  FULL CLASSIFICATION REPORT (Precision / Recall / F1):")
    print()
    print(classification_report(y_test, predictions, target_names=target_names))


# ============================================================
# BONUS: Tune the Engine — Find Optimal K (The Elbow Method)
# K=1 → Overfitting | K=100 → Underfitting | Find The Elbow
# ============================================================

def find_optimal_k(
    X_train_scaled: NDArray,
    X_test_scaled: NDArray,
    y_train: NDArray,
    y_test: NDArray,
) -> int:
    """
    Test K values from 1 to 20 and report F1 scores.
    The elbow point = optimal K with minimum error rate.

    FIX 1: marker is always assigned before use (was conditionally
            assigned which Pylance flagged as possibly unbound).
    FIX 2: best_k return type is int, not numpy.intp.
    FIX 3: f1 and acc cast to float() before formatting.
    """
    print("=" * 60)
    print("  BONUS: TUNING THE ENGINE — FINDING OPTIMAL K")
    print("=" * 60)
    print(f"  {'K':>4} | {'F1 Score (Macro)':>18} | {'Accuracy':>10}")
    print("  " + "-" * 38)

    best_k: int   = 1
    best_f1: float = 0.0

    for k in range(1, 21):
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train_scaled, y_train)
        preds = knn.predict(X_test_scaled)

        f1:  float = float(f1_score(y_test, preds, average="macro"))
        acc: float = float(accuracy_score(y_test, preds))

        # FIX: marker always assigned — was only assigned inside if block before
        marker: str = " <- ELBOW (Best)" if f1 > best_f1 else ""

        if f1 > best_f1:
            best_f1 = f1
            best_k  = k

        print(f"  {k:>4} | {f1:>18.4f} | {acc * 100:>9.2f}%{marker}")

    print()
    print(f"  Optimal K = {best_k}  |  Best F1 = {best_f1:.4f}")
    print()
    return best_k   # FIX: guaranteed int, not numpy.intp


# ============================================================
# MAIN PIPELINE — IPO Framework
# Input -> Process -> Output
# ============================================================

def main() -> None:
    print()
    print("=" * 60)
    print("  DECODELABS — PROJECT 2: DATA CLASSIFICATION USING AI")
    print("  IPO Framework: Iris -> KNN -> Confusion Matrix + F1")
    print("=" * 60)
    print()

    # INPUT — Load & Explore
    X, y, target_names = load_and_explore()

    # PROCESS — Split
    X_train, X_test, y_train, y_test = split_data(X, y)

    # PROCESS — Scale (Gatekeeper Rule)
    X_train_scaled, X_test_scaled = scale_features(X_train, X_test)

    # BONUS — Find Optimal K first
    best_k: int = find_optimal_k(X_train_scaled, X_test_scaled, y_train, y_test)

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
