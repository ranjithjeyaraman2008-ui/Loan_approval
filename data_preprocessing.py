"""
data_preprocessing.py
---------------------
Step 1 of the Loan Approval Prediction project.

This file loads the loan dataset, cleans it, and prepares the training and
testing data.  Every other Python file imports helpers from this file, so the
same preprocessing rules are used everywhere.

Beginner-friendly idea:
    A Machine Learning model is only as good as the data we give it.
    Here we:
      1. Read the CSV file with pandas.
      2. Look for missing values with isnull().
      3. Remove duplicate rows with drop_duplicates().
      4. Split the data into training and testing parts BEFORE filling
         missing values or scaling.  This prevents "data leakage" (test
         information accidentally influencing training).
      5. Fill missing values with numbers learned ONLY from the training set.
"""

from pathlib import Path
import math

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# 1. Important paths and column names
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "loan_data.csv"
MODELS_DIR = BASE_DIR / "models"

TARGET = "Loan_Status"

# The ten applicant details collected in the Streamlit form.
NUMERICAL_FEATURES = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
]

CATEGORICAL_FEATURES = [
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
]

FEATURE_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# Columns that contain text and may need cleaning.
TEXT_COLUMNS = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
    "Loan_Status",
]

# Loan_Status in the CSV is Y (approved) or N (rejected).
STATUS_LABELS = {0: "Rejected", 1: "Approved"}

# Allowed values for the categorical form fields.  These are the values used
# while training, so user input must use the same spellings.
ALLOWED_VALUES = {
    "Married": ["No", "Yes"],
    "Dependents": ["0", "1", "2", "3+"],
    "Education": ["Graduate", "Not Graduate"],
    "Self_Employed": ["No", "Yes"],       # Yes = Self-Employed, No = Salaried
    "Property_Area": ["Rural", "Semiurban", "Urban"],
}

# Fixed settings so that every script gets exactly the same split.
TEST_SIZE = 0.20
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# 2. Reading and cleaning the dataset
# ---------------------------------------------------------------------------

def load_data(path=DATA_PATH):
    """Read the CSV file using pandas and return a DataFrame."""
    data = pd.read_csv(path)
    return data


def clean_data(data):
    """
    Clean the raw data WITHOUT filling missing values yet.

    Steps:
      - Make a copy so the original DataFrame is not changed.
      - Strip extra spaces from text columns.
      - Remove duplicate rows with drop_duplicates().
      - Remove rows that do not have a valid Loan_Status (Y or N).
    """
    cleaned = data.copy()

    # Remove duplicate records.
    cleaned = cleaned.drop_duplicates()

    # Remove extra spaces in text columns (for example " Male " -> "Male").
    for column in TEXT_COLUMNS:
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].str.strip()

    # Make sure the target column uses uppercase Y / N.
    cleaned[TARGET] = cleaned[TARGET].str.upper()

    # A row without a valid target cannot be used for supervised learning.
    cleaned = cleaned[cleaned[TARGET].isin(["Y", "N"])].copy()

    cleaned = cleaned.reset_index(drop=True)
    return cleaned


def prepare_display_data(data):
    """
    Fill missing values using statistics from the WHOLE cleaned dataset.

    This helper is used ONLY for descriptive charts and display tables.
    It is never used to train a model, so it cannot cause data leakage.
    """
    display_data = data.copy()
    for column in NUMERICAL_FEATURES:
        display_data[column] = display_data[column].fillna(display_data[column].median())
    for column in CATEGORICAL_FEATURES:
        display_data[column] = display_data[column].fillna(display_data[column].mode().iloc[0])
    return display_data


# ---------------------------------------------------------------------------
# 3. Pandas practice operations required by the project
# ---------------------------------------------------------------------------

def filter_applicants(data, min_total_income=3000, credit_history=1):
    """
    Filter applicants by total monthly income and credit history.

    NOTE: This filter is for analysis / demonstration only.  We do NOT train
    the models on this filtered subset, because removing low-income or
    poor-credit applicants would bias the model and hide rejected examples.
    """
    total_income = data["ApplicantIncome"] + data["CoapplicantIncome"]
    condition = (total_income >= min_total_income) & (data["Credit_History"] == credit_history)
    return data.loc[condition].copy()


def sort_applicants(data, ascending=False):
    """Sort applicants by ApplicantIncome and LoanAmount."""
    return data.sort_values(
        by=["ApplicantIncome", "LoanAmount"], ascending=ascending
    ).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. Separating X and y, and splitting the data
# ---------------------------------------------------------------------------

def separate_features_target(data):
    """
    Separate independent variables (X) and dependent variable (y).

    X = the 10 applicant details used for learning.
    y = Loan_Status converted to numbers: Y -> 1 (Approved), N -> 0 (Rejected).
    """
    X = data[FEATURE_COLUMNS].copy()
    y = data[TARGET].map({"Y": 1, "N": 0})
    if y.isna().any():
        raise ValueError("Loan_Status must contain only 'Y' or 'N'.")
    y = y.astype(int)
    return X, y


def split_data(data, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """
    Split cleaned data into training (80%) and testing (20%) parts.

    stratify=y keeps the same Approved/Rejected proportion in both parts.
    Missing values are still present here; models fill them inside their
    pipelines using only the training data.
    """
    X, y = separate_features_target(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


# ---------------------------------------------------------------------------
# 5. Filling missing values using training-only statistics
# ---------------------------------------------------------------------------

def get_fill_values(X_train):
    """
    Learn fill values ONLY from the training features:
      - Median for numerical columns
      - Mode (most frequent value) for categorical columns
    """
    fill_values = {}
    for column in NUMERICAL_FEATURES:
        fill_values[column] = float(X_train[column].median())
    for column in CATEGORICAL_FEATURES:
        fill_values[column] = X_train[column].mode().iloc[0]
    return fill_values


def fill_missing_values(X_train, X_test, fill_values=None):
    """
    Fill missing values with fillna() using the values learned from X_train.

    The same fill values are applied to training and test data, so no test
    information leaks into training.
    """
    if fill_values is None:
        fill_values = get_fill_values(X_train)

    train_filled = X_train.fillna(value=fill_values).copy()
    test_filled = X_test.fillna(value=fill_values).copy()
    return train_filled, test_filled, fill_values


# ---------------------------------------------------------------------------
# 6. Reusable preprocessing pipeline for KNN and GaussianNB
# ---------------------------------------------------------------------------

def build_scaled_onehot_preprocessor():
    """
    Build a Scikit-learn ColumnTransformer that prepares the ten raw features.

    Numerical columns:
        SimpleImputer(median)  -> fills missing numbers using training medians
        StandardScaler()       -> normalizes values to mean 0, spread 1

    Categorical columns:
        SimpleImputer(most_frequent) -> fills missing text using training mode
        OneHotEncoder()              -> converts each category to 0/1 columns

    The preprocessor is fitted on the training data only (inside a Pipeline),
    so medians, modes, scaler values and category lists never see test data.
    """
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return preprocessor


# ---------------------------------------------------------------------------
# 7. Validating and preparing a single applicant (used by form + CLI tests)
# ---------------------------------------------------------------------------

def _number(value, name, minimum=None, maximum=None, strictly_positive=False):
    """Convert a form value to a finite float and check its range."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, not True/False.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a valid number.") from None

    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number.")

    if strictly_positive and number <= 0:
        raise ValueError(f"{name} must be greater than 0.")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")
    return number


def create_applicant_dataframe(
    applicant_income,
    coapplicant_income,
    loan_amount,
    loan_amount_term,
    credit_history,
    education,
    self_employed,
    married,
    dependents,
    property_area,
):
    """
    Validate user input and return a one-row DataFrame with the same ten
    columns and order that the models saw during training.

    Input meanings:
      - self_employed: "Yes" or "No" (No means salaried)
      - married: "Yes" or "No"
      - dependents: "0", "1", "2" or "3+"
      - credit_history: 1 (good) or 0 (poor)
    """
    applicant_income = _number(applicant_income, "Applicant Income", strictly_positive=True)
    coapplicant_income = _number(coapplicant_income, "Co-applicant Income", minimum=0)
    loan_amount = _number(loan_amount, "Loan Amount", strictly_positive=True)
    loan_amount_term = _number(
        loan_amount_term, "Loan Amount Term", minimum=12, maximum=600
    )

    if isinstance(credit_history, bool) or credit_history not in (0, 1, 0.0, 1.0, "0", "1"):
        raise ValueError("Credit History must be 1 (good) or 0 (poor).")
    credit_history = int(float(credit_history))

    values = {
        "Married": str(married).strip(),
        "Dependents": str(dependents).strip(),
        "Education": str(education).strip(),
        "Self_Employed": str(self_employed).strip(),
        "Property_Area": str(property_area).strip(),
    }
    for column, text in values.items():
        if text not in ALLOWED_VALUES[column]:
            allowed = ", ".join(ALLOWED_VALUES[column])
            raise ValueError(f"Invalid {column} value '{text}'. Allowed values: {allowed}.")

    applicant = {
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_amount_term,
        "Credit_History": credit_history,
        "Married": values["Married"],
        "Dependents": values["Dependents"],
        "Education": values["Education"],
        "Self_Employed": values["Self_Employed"],
        "Property_Area": values["Property_Area"],
    }
    return pd.DataFrame([applicant], columns=FEATURE_COLUMNS)


# ---------------------------------------------------------------------------
# 8. Run this file directly to see every preprocessing step in action
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("LOAN DATA PREPROCESSING")
    print("=" * 70)

    raw_data = load_data()
    print("\n1. Dataset loaded with pd.read_csv()")
    print("   Shape:", raw_data.shape)
    print(raw_data.head())

    print("\n2. Missing values found with isnull().sum():")
    print(raw_data.isnull().sum())

    duplicate_count = raw_data.duplicated().sum()
    cleaned_data = clean_data(raw_data)
    print(f"\n3. Duplicate records removed with drop_duplicates(): {duplicate_count}")
    print("   Rows after cleaning:", len(cleaned_data))
    print("   Missing values still present (we fill them after the split):")
    print(cleaned_data.isnull().sum().sum())

    print("\n4. Filter example: total income >= 3000 and Credit_History == 1")
    filtered = filter_applicants(cleaned_data, min_total_income=3000, credit_history=1)
    print("   Applicants matching the filter:", len(filtered))

    sorted_data = sort_applicants(cleaned_data, ascending=False)
    print("\n5. Top 5 applicants sorted by income (highest first):")
    print(sorted_data[["Loan_ID", "ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Status"]].head())

    X_train, X_test, y_train, y_test = split_data(cleaned_data)
    print("\n6. Data split with train_test_split()")
    print("   Training rows:", len(X_train), "| Testing rows:", len(X_test))
    print("   Training approval rate:", round(y_train.mean(), 3))
    print("   Testing approval rate: ", round(y_test.mean(), 3))

    X_train_filled, X_test_filled, fill_values = fill_missing_values(X_train, X_test)
    print("\n7. Fill values learned ONLY from training data and applied with fillna():")
    for column, value in fill_values.items():
        print(f"   {column:<20} -> {value}")
    print("   Missing values left in training:", int(X_train_filled.isnull().sum().sum()))
    print("   Missing values left in testing: ", int(X_test_filled.isnull().sum().sum()))

    print("\n8. Example validated applicant:")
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
    print(sample.to_string(index=False))


if __name__ == "__main__":
    main()
