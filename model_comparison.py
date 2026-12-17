"""
model_comparison.py
-------------------
Trains all models, evaluates the saved models on the untouched test set, and
prints a fair comparison.

Important distinction:
  * KNN and Naive Bayes are CLASSIFICATION models -> predict Approved / Rejected.
  * Linear Regression is a REGRESSION model -> predicts a loan amount.
  * FP-Growth is an ASSOCIATION-RULE MINING method -> finds patterns; it is not
    compared using classification accuracy.

Run this file after installing the requirements:
    python model_comparison.py
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)

from data_preprocessing import (
    MODELS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    clean_data,
    load_data,
    split_data,
)


# ---------------------------------------------------------------------------
# 1. Where the trained models are saved
# ---------------------------------------------------------------------------

KNN_MODEL_PATH = MODELS_DIR / "knn_model.pkl"
NAIVE_BAYES_MODEL_PATH = MODELS_DIR / "naive_bayes_model.pkl"
LINEAR_REGRESSION_MODEL_PATH = MODELS_DIR / "linear_regression_model.pkl"

REQUIRED_MODEL_PATHS = [
    KNN_MODEL_PATH,
    NAIVE_BAYES_MODEL_PATH,
    LINEAR_REGRESSION_MODEL_PATH,
]

KNN_DISPLAY_NAME = "KNN (k=5)"
NAIVE_BAYES_VARIANTS = ["GaussianNB", "CategoricalNB"]
CLASSIFICATION_MODEL_NAMES = [KNN_DISPLAY_NAME] + NAIVE_BAYES_VARIANTS


# ---------------------------------------------------------------------------
# 2. Metric helpers
# ---------------------------------------------------------------------------

def classification_metrics(y_true, y_pred):
    """
    Calculate accuracy, precision, recall, F1-score and a confusion matrix.

    The positive class is 1 = Approved.
    Confusion matrix layout (rows = actual, columns = predicted):
                      Predicted Rejected   Predicted Approved
        Actual Rejected        TN                 FP
        Actual Approved        FN                 TP
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def regression_metrics(y_true, y_pred):
    """Calculate R-squared, MAE and RMSE for a numerical prediction model."""
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "n": int(len(y_true)),
    }


def model_selection_key(metrics):
    """
    Rule used to select the best classifier from ACTUAL test performance:
      1. Highest F1-score (balances precision and recall)
      2. Then highest accuracy
      3. Then highest recall for the Approved class
    """
    return (metrics["f1"], metrics["accuracy"], metrics["recall"])


def select_best_classifier(classification_results):
    """Return the name of the classifier with the best test performance."""
    return max(classification_results, key=lambda name: model_selection_key(classification_results[name]))


# ---------------------------------------------------------------------------
# 3. Training all models (used by 'python model_comparison.py')
# ---------------------------------------------------------------------------

def models_available():
    """Check whether all three saved model files exist."""
    return all(path.exists() for path in REQUIRED_MODEL_PATHS)


def train_all_models():
    """
    Train and save KNN, Naive Bayes and Linear Regression, then mine
    FP-Growth patterns.  Imports are inside the function to keep this file
    free of circular imports when other scripts import its metric helpers.
    """
    from knn import train_knn
    from naive_bayes import train_naive_bayes
    from linear_regression import train_linear_regression
    from fp_growth import mine_rules_from_training_data

    print("Training KNN ...")
    train_knn()
    print("Training Naive Bayes (GaussianNB + CategoricalNB) ...")
    train_naive_bayes()
    print("Training Linear Regression ...")
    train_linear_regression()
    print("Mining FP-Growth association rules ...")
    fp_result = mine_rules_from_training_data()
    return fp_result


# ---------------------------------------------------------------------------
# 4. Evaluating the saved models on the test set
# ---------------------------------------------------------------------------

def evaluate_saved_models():
    """
    Load the saved model files and evaluate them on the SAME stratified test
    split used during training.  Test data is never used to fit the models.
    """
    from linear_regression import REGRESSION_FEATURES, get_linear_equation

    missing = [str(path) for path in REQUIRED_MODEL_PATHS if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Saved model files are missing: " + ", ".join(missing)
            + ". Run 'python model_comparison.py' first."
        )

    data = clean_data(load_data())
    X_train, X_test, y_train, y_test = split_data(data)

    knn_model = joblib.load(KNN_MODEL_PATH)
    nb_bundle = joblib.load(NAIVE_BAYES_MODEL_PATH)
    linear_model = joblib.load(LINEAR_REGRESSION_MODEL_PATH)

    # ---- Classification: KNN and both Naive Bayes variants ----
    classification = {}
    predictions = {}

    knn_pred = knn_model.predict(X_test)
    classification[KNN_DISPLAY_NAME] = classification_metrics(y_test, knn_pred)
    predictions[KNN_DISPLAY_NAME] = knn_pred

    for variant in NAIVE_BAYES_VARIANTS:
        variant_model = nb_bundle["models"][variant]
        variant_pred = variant_model.predict(X_test)
        classification[variant] = classification_metrics(y_test, variant_pred)
        predictions[variant] = variant_pred

    selected_classifier = select_best_classifier(classification)

    # ---- Regression: predict LoanAmount for test rows where it is known ----
    regression_test_mask = X_test["LoanAmount"].notna()
    X_regression_test = X_test.loc[regression_test_mask, REGRESSION_FEATURES]
    y_regression_test = X_test.loc[regression_test_mask, "LoanAmount"]
    regression_pred = linear_model.predict(X_regression_test)

    regression_result = regression_metrics(y_regression_test, regression_pred)
    regression_result["n_train"] = int(X_train["LoanAmount"].notna().sum())
    regression_result["n_test"] = int(regression_test_mask.sum())
    regression_result["intercept"] = float(linear_model.named_steps["regressor"].intercept_)
    regression_result["equation"] = get_linear_equation(linear_model)

    return {
        "split": {
            "total_rows": int(len(data)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_approval_rate": float(y_train.mean()),
            "test_approval_rate": float(y_test.mean()),
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
        },
        "classification": classification,
        "selected_classifier": selected_classifier,
        "selected_nb_variant": nb_bundle["selected_name"],
        "regression": regression_result,
        "raw_test": {
            "y_true": y_test.tolist(),
            "predictions": {name: values.tolist() for name, values in predictions.items()},
            "lr_actual": y_regression_test.tolist(),
            "lr_pred": regression_pred.tolist(),
        },
    }


def results_table(results):
    """Turn classification metrics into a neat pandas DataFrame."""
    rows = []
    for name in CLASSIFICATION_MODEL_NAMES:
        metrics = results["classification"][name]
        rows.append(
            {
                "Model": name,
                "Accuracy": round(metrics["accuracy"], 4),
                "Precision": round(metrics["precision"], 4),
                "Recall": round(metrics["recall"], 4),
                "F1-score": round(metrics["f1"], 4),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Run this file directly for the full experiment
# ---------------------------------------------------------------------------

def main():
    print("=" * 74)
    print("TRAINING ALL MODELS")
    print("=" * 74)
    train_all_models()

    results = evaluate_saved_models()
    split = results["split"]

    print("\n" + "=" * 74)
    print("MODEL COMPARISON ON THE UNSEEN TEST SET")
    print("=" * 74)
    print(f"Total cleaned rows : {split['total_rows']}")
    print(f"Training rows      : {split['train_rows']}  (80%)")
    print(f"Testing rows       : {split['test_rows']}  (20%)")
    print(f"Random state       : {split['random_state']} (stratified split)")
    print("Test approval rate : {:.2%}".format(split["test_approval_rate"]))

    print("\nClassification performance (positive class = Approved):")
    table = results_table(results)
    print(table.to_string(index=False))

    print("\nConfusion matrices (rows = actual, columns = predicted [Rejected, Approved]):")
    for name in CLASSIFICATION_MODEL_NAMES:
        matrix = results["classification"][name]["confusion_matrix"]
        print(f"  {name:<14} {matrix}")

    print(f"\nBest Naive Bayes variant : {results['selected_nb_variant']} (saved in naive_bayes_model.pkl)")
    best = results["selected_classifier"]
    best_metrics = results["classification"][best]
    print(
        f"SELECTED CLASSIFIER      : {best} "
        f"(test F1 = {best_metrics['f1']:.4f}, accuracy = {best_metrics['accuracy']:.4f})"
    )
    print("Selection rule: highest test F1-score, then accuracy, then recall.")

    reg = results["regression"]
    print("\nLinear Regression (separate numerical prediction - NOT an approval classifier):")
    print(f"  Target       : LoanAmount (thousands)")
    print(f"  Train rows   : {reg['n_train']} | Test rows: {reg['n_test']} (rows with known LoanAmount)")
    print(f"  R-squared    : {reg['r2']:.4f}")
    print(f"  MAE          : {reg['mae']:.2f} thousand")
    print(f"  RMSE         : {reg['rmse']:.2f} thousand")
    print("  Note: the linear relationship is weak on this small dataset, so use the")
    print("        predicted loan amount only as a rough numerical estimate.")

    print("\nFP-Growth association rules were mined from the training split only.")
    print("They describe patterns and are NOT used to calculate classification accuracy.")
    print("\nEducational project only - predictions do not guarantee bank approval.")


if __name__ == "__main__":
    main()
