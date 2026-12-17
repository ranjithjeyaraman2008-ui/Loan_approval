"""
naive_bayes.py
--------------
Algorithm 2: Naive Bayes for loan approval classification.

Two versions are implemented and compared:

1. GaussianNB
   Used with the scaled numerical features plus one-hot encoded categorical
   features.  It assumes each feature is roughly normally distributed.

2. CategoricalNB
   Works naturally with categorical (discrete) data.  Numerical columns are
   first converted into 5 equal-width bins using KBinsDiscretizer, and
   categorical columns are encoded as integer categories using OrdinalEncoder.
   CategoricalNB then estimates probabilities for each category.

Naive Bayes uses Bayes' Theorem:
    P(Approved | applicant details) is proportional to
    P(Approved) x P(detail 1 | Approved) x P(detail 2 | Approved) x ...

The variant with the better ACTUAL test F1-score is selected and saved in
'naive_bayes_model.pkl'.  The file stores both trained variants, so the
Streamlit app can display real test results for both.
"""

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OrdinalEncoder

from data_preprocessing import (
    CATEGORICAL_FEATURES,
    MODELS_DIR,
    NUMERICAL_FEATURES,
    STATUS_LABELS,
    build_scaled_onehot_preprocessor,
    clean_data,
    create_applicant_dataframe,
    load_data,
    split_data,
)
from model_comparison import (
    NAIVE_BAYES_MODEL_PATH,
    NAIVE_BAYES_VARIANTS,
    classification_metrics,
    model_selection_key,
)


def build_gaussian_nb_model():
    """GaussianNB Pipeline: impute + scale + one-hot encode -> GaussianNB."""
    model = Pipeline(
        steps=[
            ("preprocessor", build_scaled_onehot_preprocessor()),
            ("nb", GaussianNB()),
        ]
    )
    return model


def build_categorical_nb_preprocessor():
    """
    Prepare features for CategoricalNB.

    Numerical columns -> SimpleImputer(median) -> KBinsDiscretizer
        KBinsDiscretizer(encode="ordinal") turns each number into a bin number
        such as 0, 1, 2, 3 or 4.  The bin edges are learned from training data.

    Categorical columns -> SimpleImputer(mode) -> OrdinalEncoder
        OrdinalEncoder gives each category an integer code (0, 1, 2, ...).
        Unknown categories become NaN and are filled with the most frequent
        training code by a second SimpleImputer, so the model never crashes.
    """
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "binner",
                KBinsDiscretizer(
                    n_bins=5,
                    encode="ordinal",
                    strategy="uniform",
                    subsample=None,
                ),
            ),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ordinal",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                ),
            ),
            ("unknown_imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return preprocessor


def build_categorical_nb_model():
    """CategoricalNB Pipeline for discrete / binned features."""
    model = Pipeline(
        steps=[
            ("preprocessor", build_categorical_nb_preprocessor()),
            ("nb", CategoricalNB()),
        ]
    )
    return model


def train_naive_bayes(save=True):
    """
    Train GaussianNB and CategoricalNB on the training split.

    The model with the higher test F1-score is marked as the selected Naive
    Bayes model and both models are stored in one file:
        naive_bayes_model.pkl
    """
    data = clean_data(load_data())
    X_train, X_test, y_train, y_test = split_data(data)

    models = {
        "GaussianNB": build_gaussian_nb_model(),
        "CategoricalNB": build_categorical_nb_model(),
    }

    test_metrics = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        test_metrics[name] = classification_metrics(y_test, predictions)

    selected_name = max(
        NAIVE_BAYES_VARIANTS,
        key=lambda variant: model_selection_key(test_metrics[variant]),
    )

    bundle = {
        "selected_name": selected_name,
        "selected_model": models[selected_name],
        "models": models,
    }

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, NAIVE_BAYES_MODEL_PATH)
    return bundle


def load_naive_bayes_bundle(path=NAIVE_BAYES_MODEL_PATH):
    """Load the dictionary containing both Naive Bayes models."""
    if not path.exists():
        raise FileNotFoundError(
            f"Naive Bayes model not found at {path}. Run 'python naive_bayes.py' first."
        )
    return joblib.load(path)


def predict_naive_bayes(bundle, applicant_df):
    """Predict loan approval using the selected Naive Bayes variant."""
    model = bundle["selected_model"]
    variant = bundle["selected_name"]

    predicted_class = int(model.predict(applicant_df)[0])
    probabilities = model.predict_proba(applicant_df)[0]
    return {
        "prediction": predicted_class,
        "label": STATUS_LABELS[predicted_class],
        "approval_probability": float(probabilities[1]),
        "rejection_probability": float(probabilities[0]),
        "variant": variant,
    }


def main():
    print("=" * 70)
    print("ALGORITHM 2: NAIVE BAYES")
    print("=" * 70)

    bundle = train_naive_bayes()
    data = clean_data(load_data())
    _, X_test, _, y_test = split_data(data)

    print("Test set results (positive class = Approved):")
    for variant in NAIVE_BAYES_VARIANTS:
        predictions = bundle["models"][variant].predict(X_test)
        metrics = classification_metrics(y_test, predictions)
        print(f"\n  {variant}")
        print(f"    Accuracy : {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)")
        print(f"    Precision: {metrics['precision']:.4f}")
        print(f"    Recall   : {metrics['recall']:.4f}")
        print(f"    F1-score : {metrics['f1']:.4f}")
        print("    Confusion matrix (actual rows, predicted columns [Rejected, Approved]):")
        for row in metrics["confusion_matrix"]:
            print("     ", row)

    print(f"\nSelected Naive Bayes variant: {bundle['selected_name']}")
    print("Both variants saved in:", NAIVE_BAYES_MODEL_PATH)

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
    result = predict_naive_bayes(bundle, sample)
    print("\nSample applicant prediction:")
    print(
        f"  Naive Bayes ({result['variant']}): {result['label']} "
        f"(approval probability = {result['approval_probability']:.2%})"
    )


if __name__ == "__main__":
    main()
