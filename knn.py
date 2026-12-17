"""
knn.py
------
Algorithm 1: K-Nearest Neighbors (KNN) for loan approval classification.

Beginner-friendly explanation:
    KNN keeps all training examples.  To predict a new applicant, it finds
    the K = 5 most similar applicants in the training data (using scaled
    features) and lets them "vote".
        Majority Approved -> predict Approved
        Majority Rejected -> predict Rejected

Why scaling?
    Income can be thousands while Credit_History is 0 or 1.  Without scaling,
    income would dominate the distance calculation.  StandardScaler puts all
    numerical features on a similar scale.  Scaling is inside the Pipeline, so
    it is fitted on training data only (no data leakage).
"""

import joblib

from data_preprocessing import (
    MODELS_DIR,
    STATUS_LABELS,
    build_scaled_onehot_preprocessor,
    clean_data,
    create_applicant_dataframe,
    load_data,
    split_data,
)
from model_comparison import KNN_MODEL_PATH, KNN_DISPLAY_NAME, classification_metrics
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline


def build_knn_model(n_neighbors=5):
    """Create the KNN Pipeline: preprocessing first, then the classifier."""
    model = Pipeline(
        steps=[
            ("preprocessor", build_scaled_onehot_preprocessor()),
            ("knn", KNeighborsClassifier(n_neighbors=n_neighbors)),
        ]
    )
    return model


def train_knn(n_neighbors=5, save=True):
    """
    Train KNN on the training split and save the fitted Pipeline to disk.

    The Pipeline contains the imputer, StandardScaler, OneHotEncoder and KNN,
    so loading 'knn_model.pkl' is enough to preprocess new applicants exactly
    the same way as during training.
    """
    data = clean_data(load_data())
    X_train, X_test, y_train, y_test = split_data(data)

    model = build_knn_model(n_neighbors=n_neighbors)
    model.fit(X_train, y_train)  # preprocessing is fitted ONLY on X_train

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, KNN_MODEL_PATH)
    return model


def load_knn_model(path=KNN_MODEL_PATH):
    """Load the saved KNN Pipeline."""
    if not path.exists():
        raise FileNotFoundError(
            f"KNN model not found at {path}. Run 'python knn.py' first."
        )
    return joblib.load(path)


def predict_knn(model, applicant_df):
    """
    Predict Approved / Rejected for one applicant row and return the
    probability of approval based on the 5 neighbors' votes.
    """
    predicted_class = int(model.predict(applicant_df)[0])
    probabilities = model.predict_proba(applicant_df)[0]
    return {
        "prediction": predicted_class,
        "label": STATUS_LABELS[predicted_class],
        "approval_probability": float(probabilities[1]),
        "rejection_probability": float(probabilities[0]),
        "neighbors": int(model.named_steps["knn"].n_neighbors),
    }


def main():
    print("=" * 70)
    print("ALGORITHM 1: K-NEAREST NEIGHBORS (KNN)")
    print("=" * 70)

    model = train_knn(n_neighbors=5)
    print("KNN model trained and saved to:", KNN_MODEL_PATH)

    # Evaluate on the same unseen test split used for comparison.
    data = clean_data(load_data())
    _, X_test, _, y_test = split_data(data)
    y_pred = model.predict(X_test)
    metrics = classification_metrics(y_test, y_pred)

    print("\nTest set results (positive class = Approved):")
    print(f"  Accuracy : {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall   : {metrics['recall']:.4f}")
    print(f"  F1-score : {metrics['f1']:.4f}")
    print("  Confusion matrix (rows = actual, columns = predicted [Rejected, Approved]):")
    for row in metrics["confusion_matrix"]:
        print("   ", row)

    sample = create_applicant_dataframe(
        applicant_income=5000,
        coapplicant_income=1500,
        loan_amount=120,
        loan_amount_term=360,
        credit_history=1,
        education="Graduate",
        self_employed="No",
        married="Yes",
        dependents="1",
        property_area="Semiurban",
    )
    result = predict_knn(model, sample)
    print("\nSample applicant prediction:")
    print(
        f"  {KNN_DISPLAY_NAME}: {result['label']} "
        f"(approval probability = {result['approval_probability']:.2%})"
    )


if __name__ == "__main__":
    main()
