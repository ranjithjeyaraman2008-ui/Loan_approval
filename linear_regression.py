"""
linear_regression.py
--------------------
Algorithm 4: Linear Regression for a NUMERICAL prediction.

Important:
    Linear Regression is NOT used here to classify Approved / Rejected.
    Instead, it predicts a number: the expected LoanAmount (in thousands)
    for an applicant profile.

Equation:
    Y = m1*x1 + m2*x2 + ... + c
    Y  = predicted LoanAmount (thousands)
    mi = coefficients (slope for each feature)
    xi = applicant details
    c  = intercept

How the data is protected from leakage:
    - LoanAmount is the TARGET and is therefore NOT used as an input feature.
    - Rows with a missing LoanAmount are not used to train this model,
      because inventing the target value would teach the model wrong answers.
    - The 80/20 split is the same stratified split used by the classifiers.
"""

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from data_preprocessing import (
    CATEGORICAL_FEATURES,
    MODELS_DIR,
    clean_data,
    create_applicant_dataframe,
    load_data,
    split_data,
)
from model_comparison import LINEAR_REGRESSION_MODEL_PATH, regression_metrics


# Inputs used to predict LoanAmount.  LoanAmount itself is excluded (target).
REGRESSION_NUMERICAL_FEATURES = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "Loan_Amount_Term",
    "Credit_History",
]
REGRESSION_FEATURES = REGRESSION_NUMERICAL_FEATURES + CATEGORICAL_FEATURES


def build_linear_preprocessor():
    """
    Prepare features for Linear Regression.

    We do not scale here because keeping the original units makes the
    coefficients easier to read:
        e.g. +0.008 x ApplicantIncome means +0.008 thousand LoanAmount
             for each extra unit of monthly income.
    OneHotEncoder(drop="first") leaves one category out as the baseline group.
    """
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    drop="first",
                ),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, REGRESSION_NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return preprocessor


def build_linear_regression_model():
    """Create the Linear Regression Pipeline."""
    model = Pipeline(
        steps=[
            ("preprocessor", build_linear_preprocessor()),
            ("regressor", LinearRegression()),
        ]
    )
    return model


def train_linear_regression(save=True):
    """
    Train Linear Regression to predict LoanAmount and save the Pipeline.
    Only training rows with a known LoanAmount are used for fitting.
    """
    data = clean_data(load_data())
    X_train, _, _, _ = split_data(data)

    known_amount = X_train["LoanAmount"].notna()
    X_train_regression = X_train.loc[known_amount, REGRESSION_FEATURES]
    y_train_regression = X_train.loc[known_amount, "LoanAmount"]

    model = build_linear_regression_model()
    model.fit(X_train_regression, y_train_regression)

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, LINEAR_REGRESSION_MODEL_PATH)
    return model


def load_linear_regression_model(path=LINEAR_REGRESSION_MODEL_PATH):
    """Load the saved Linear Regression Pipeline."""
    if not path.exists():
        raise FileNotFoundError(
            f"Linear Regression model not found at {path}. "
            "Run 'python linear_regression.py' first."
        )
    return joblib.load(path)


def predict_linear_regression(model, applicant_df):
    """
    Predict the expected LoanAmount (thousands) for one applicant row.

    The applicant DataFrame also contains a LoanAmount column (entered by the
    user), but the Pipeline ignores it because it is not a regression feature.
    """
    predicted = float(model.predict(applicant_df)[0])
    return predicted


def friendly_feature_name(encoded_name):
    """Convert 'cat__Married_Yes' into 'Married = Yes' for display."""
    if encoded_name.startswith("num__"):
        return encoded_name.replace("num__", "", 1)
    if encoded_name.startswith("cat__"):
        raw_name = encoded_name.replace("cat__", "", 1)
        for column in CATEGORICAL_FEATURES:
            prefix = column + "_"
            if raw_name.startswith(prefix):
                return f"{column} = {raw_name[len(prefix):]}"
        return raw_name
    return encoded_name


def get_linear_terms(model):
    """Return the intercept and coefficients in readable form."""
    regressor = model.named_steps["regressor"]
    preprocessor = model.named_steps["preprocessor"]
    encoded_names = list(preprocessor.get_feature_names_out())

    terms = []
    for name, coefficient in zip(encoded_names, regressor.coef_):
        terms.append(
            {
                "feature": friendly_feature_name(name),
                "coefficient": float(coefficient),
            }
        )
    return {
        "intercept": float(regressor.intercept_),
        "terms": terms,
    }


def get_linear_equation(model):
    """Build a readable equation string: Y = c + m1*x1 + m2*x2 + ..."""
    info = get_linear_terms(model)
    parts = [f"{info['intercept']:.2f}"]
    for term in info["terms"]:
        sign = "+" if term["coefficient"] >= 0 else "-"
        parts.append(f"{sign} {abs(term['coefficient']):.4f} x {term['feature']}")
    return "Predicted LoanAmount (thousand) = " + " ".join(parts)


def main():
    print("=" * 70)
    print("ALGORITHM 4: LINEAR REGRESSION (NUMERICAL PREDICTION)")
    print("=" * 70)

    model = train_linear_regression()
    print("Linear Regression model trained and saved to:", LINEAR_REGRESSION_MODEL_PATH)

    data = clean_data(load_data())
    X_train, X_test, _, _ = split_data(data)
    test_known = X_test["LoanAmount"].notna()

    X_test_regression = X_test.loc[test_known, REGRESSION_FEATURES]
    y_test_regression = X_test.loc[test_known, "LoanAmount"]
    y_pred = model.predict(X_test_regression)
    metrics = regression_metrics(y_test_regression, y_pred)

    print("\nTest set results (rows with known LoanAmount):")
    print(f"  Training rows used : {int(X_train['LoanAmount'].notna().sum())}")
    print(f"  Testing rows used  : {metrics['n']}")
    print(f"  R-squared (R2)     : {metrics['r2']:.4f}")
    print(f"  MAE                : {metrics['mae']:.2f} thousand")
    print(f"  RMSE               : {metrics['rmse']:.2f} thousand")
    print("  Note: R2 is low on this small dataset, so the predicted amount is only")
    print("        a rough estimate. This model is NOT used to approve or reject loans.")

    print("\nLearned equation (Y = m*x + c):")
    print(" ", get_linear_equation(model))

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
    predicted_amount = predict_linear_regression(model, sample)
    print("\nSample applicant numerical prediction:")
    print(f"  Requested LoanAmount          : {sample['LoanAmount'].iloc[0]:.1f} thousand")
    print(f"  Predicted expected LoanAmount : {predicted_amount:.2f} thousand")
    print("  (This is a numerical estimate, not an approval decision.)")


if __name__ == "__main__":
    main()
