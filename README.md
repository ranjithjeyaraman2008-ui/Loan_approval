# 🏦 AI-Based Loan Approval Prediction System (LoanIQ)

A complete, beginner-friendly **college Machine Learning mini project** that predicts whether a loan application is likely to be **Approved** or **Rejected**, estimates a numerical loan amount, and discovers hidden patterns in historical applications.

Built with **Python, pandas, NumPy, Matplotlib, scikit-learn, mlxtend and Streamlit**.

> ⚠️ **Educational disclaimer:** This project is for learning only. Predictions are statistical estimates based on a small public dataset. They are **not** a bank approval, a credit score, or financial advice, and **never guarantee** that a loan will be approved or rejected.

---

## 📑 Table of Contents

1. [Project at a Glance](#1-project-at-a-glance)
2. [Dataset: What Was Used and Why](#2-dataset-what-was-used-and-why)
3. [Project Structure](#3-project-structure)
4. [Installation (Windows PowerShell / CMD)](#4-installation-windows-powershell--cmd)
5. [How to Run](#5-how-to-run)
6. [Dashboard Pages and Charts](#6-dashboard-pages-and-charts)
7. [Data Preprocessing and Leakage Prevention](#7-data-preprocessing-and-leakage-prevention)
8. [Algorithms Explained for Beginners](#8-algorithms-explained-for-beginners)
9. [Actual Results (Verified)](#9-actual-results-verified)
10. [Sample Inputs and Outputs](#10-sample-inputs-and-outputs)
11. [Invalid-Input Handling](#11-invalid-input-handling)
12. [Limitations and Responsible Use](#12-limitations-and-responsible-use)
13. [Troubleshooting](#13-troubleshooting)
14. [Reproducibility and Verification](#14-reproducibility-and-verification)
15. [Quick Revision / Viva Questions](#15-quick-revision--viva-questions)

---

## 1. Project at a Glance

| Item | Details |
|---|---|
| **Project title** | AI-Based Loan Approval Prediction System (dashboard name: **LoanIQ**) |
| **Goal** | Clean loan data, train four algorithms, compare them honestly on unseen data, and present everything in an interactive dashboard |
| **Dataset file** | `dataset/loan_data.csv` — 614 applications × 13 columns |
| **Target** | `Loan_Status`: **Y = Approved**, **N = Rejected** |
| **Form inputs (10)** | Applicant Income, Co-applicant Income, Loan Amount, Loan Amount Term, Credit History, Education, Employment Status, Marital Status, Dependents, Property Area |
| **Excluded columns** | `Loan_ID` (identifier only) and `Gender` (not collected by the form) |
| **Train / test split** | 491 training rows / 123 testing rows (80/20, stratified, `random_state=42`) |
| **Saved models** | `models/knn_model.pkl`, `models/naive_bayes_model.pkl`, `models/linear_regression_model.pkl` |
| **Best classifier** | **CategoricalNB** (selected from actual test F1-score = **0.9081**, accuracy = **86.18%**) |
| **Dashboard** | 5-page Streamlit app in `app.py` with 11 Matplotlib charts (including all 7 required charts) |

### Four algorithms, four different jobs

| Algorithm | Type | What it outputs | How it is judged |
|---|---|---|---|
| **K-Nearest Neighbors (k = 5)** | Classification (supervised) | Approved / Rejected + approval probability | Accuracy, precision, recall, F1, confusion matrix |
| **Naive Bayes** (`GaussianNB` + `CategoricalNB`) | Classification (supervised) | Approved / Rejected + approval probability | Same classification metrics; better variant is selected by test F1 |
| **FP-Growth** | Association-rule mining (unsupervised) | Rules such as *Good Credit + Medium Loan + Semiurban → Approved* | Support, confidence, lift — **not** accuracy |
| **Linear Regression** (`Y = mx + c`) | Regression (supervised) | Estimated `LoanAmount` in thousands | R², MAE, RMSE — **not** an approval classifier |

---

## 2. Dataset: What Was Used and Why

### 2.1 The attached CSV did not match the project requirements

The file `C:\Users\RANJITH JEYARAMAN\Downloads\loan_data_new.csv` that was attached initially contains **45,000 rows and 14 columns** with a completely different schema:

`Age, Gender, Education, Person Income, Employee Experience, Home Onwership, Loan Amount, Loan Intent, Loan interest Rate, Loan percentage, Credit History, Credit Score, Previous Loan, Loan Status`

It **cannot** be used for this project without changing the project's definition, because:

- It has **no** `Loan_ID`, `Married`, `Dependents`, `Self_Employed`, `CoapplicantIncome`, `Loan_Amount_Term` or `Property_Area` columns.
- Its `Loan Status` target is numeric (`0` = 35,000 rows, `1` = 10,000 rows), not the required `Y` / `N`.
- Its `Credit History` takes values from 2 to 30, not the required `0` / `1`, and its `Education` uses `Master`, `High School`, `Bachelor`, `Associate`, `Doctorate` instead of `Graduate` / `Not Graduate`.
- Values use different units and meanings (for example, `Loan Amount` is in raw currency units and `Person Income` looks like annual income), so mapping it silently would produce wrong features and wrong conclusions.

Therefore the attached file was **not mapped or altered**, and the project uses the standard public dataset that has exactly the 13 required columns.

### 2.2 Dataset actually used

- **Source:** public *Loan Prediction* dataset on Kaggle (commonly mirrored on GitHub by shrikant-temburwar).
- **Downloaded from:** `https://raw.githubusercontent.com/shrikant-temburwar/Loan-Prediction-Dataset/master/train.csv`
- **Saved as:** `dataset/loan_data.csv`
- **Shape:** 614 rows × 13 columns
- **Columns:** `Loan_ID, Gender, Married, Dependents, Education, Self_Employed, ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History, Property_Area, Loan_Status`

| Fact | Value |
|---|---|
| Approved (`Y`) | 422 (68.7%) |
| Rejected (`N`) | 192 (31.3%) |
| Duplicate rows | 0 |
| Missing cells (raw, all 13 columns) | 149 |
| Missing cells in the 10 model features | 136 (the other 13 are in `Gender`, which is not a model feature) |
| Missing values in `Loan_ID`, `Education`, `ApplicantIncome`, `CoapplicantIncome`, `Property_Area`, `Loan_Status` | 0 |

> 💡 **Using your own data:** if you have another CSV with the **exact same 13 columns** (same names, `Loan_Status` as `Y`/`N`, `Credit_History` as `0`/`1`), replace `dataset/loan_data.csv` and run `python model_comparison.py` to retrain. No code changes are needed.

---

## 3. Project Structure

```text
loan_approval_project/
│
├── dataset/
│   └── loan_data.csv                  # 614-row public dataset (13 required columns)
│
├── models/
│   ├── knn_model.pkl                  # trained KNN Pipeline (preprocessing + k=5 classifier)
│   ├── naive_bayes_model.pkl          # dict: selected_name, selected_model, models{GaussianNB, CategoricalNB}
│   └── linear_regression_model.pkl    # trained Linear Regression Pipeline (predicts LoanAmount)
│
├── data_preprocessing.py              # load, clean, explore, filter, sort, split, pipelines, input validation
├── knn.py                             # Algorithm 1: KNN training, saving, loading, prediction
├── naive_bayes.py                     # Algorithm 2: GaussianNB + CategoricalNB, selects and saves the best
├── fp_growth.py                       # Algorithm 3: FP-Growth association rules + applicant matching
├── linear_regression.py               # Algorithm 4: Linear Regression for LoanAmount (Y = mx + c)
├── model_comparison.py                # trains all models, evaluates on the test set, selects best classifier
├── app.py                             # 5-page Streamlit dashboard (LoanIQ)
├── requirements.txt                   # exact tested package versions
└── README.md                          # this file
```

### What each file does

| File | Beginner-friendly explanation |
|---|---|
| `data_preprocessing.py` | The shared "data kitchen". Reads the CSV with `pd.read_csv()`, shows it, finds missing values with `isnull()`, removes duplicates with `drop_duplicates()`, cleans text, filters and sorts applicants for practice, separates `X` and `y`, splits the data with `train_test_split()`, and builds the reusable preprocessing pipelines. It also validates every form input through `create_applicant_dataframe()`. |
| `knn.py` | Trains a scikit-learn `Pipeline` = preprocessing → `KNeighborsClassifier(n_neighbors=5)`. Saves the whole pipeline to `models/knn_model.pkl` so prediction uses exactly the same imputation, scaling and encoding as training. |
| `naive_bayes.py` | Trains **both** `GaussianNB` (scaled + one-hot features) and `CategoricalNB` (binned numbers + integer-coded categories). Picks the variant with the better actual test performance and saves a dictionary bundle with both models and the selected one. |
| `fp_growth.py` | Turns each training application into a "shopping basket" of items (income band, loan band, credit history, education, employment, marital status, dependents, property area, outcome). Runs `TransactionEncoder` → `fpgrowth()` → `association_rules()` from `mlxtend`, filters rules, and finds rules that match a new applicant. **Not a classifier.** |
| `linear_regression.py` | Trains `LinearRegression` to predict **`LoanAmount`** (in thousands) from the other applicant details. Prints the learned equation in the form `Y = mx + c` with readable coefficients. **Not an approval classifier.** |
| `model_comparison.py` | The referee. Trains all three saved models (plus mines FP-Growth), loads them back, evaluates them on the same untouched 123-row test set, prints accuracy/precision/recall/F1, confusion matrices, R²/MAE/RMSE, and applies the selection rule. |
| `app.py` | The Streamlit dashboard with five pages: Home, Dataset Analysis, Machine Learning Models, Loan Prediction and Analytics Dashboard. Every metric, chart and prediction is computed live from the data and the saved `.pkl` files — nothing is hard-coded. |
| `requirements.txt` | Exact package versions used to train the models and run the dashboard. |
| `dataset/loan_data.csv` | The data the whole project learns from. |
| `models/*.pkl` | The "trained brain" files loaded by the dashboard. |

---

## 4. Installation (Windows PowerShell / CMD)

**Tested environment:** Windows, **Python 3.12**, packages listed in `requirements.txt`.

### Step 1 — Open a terminal in the project folder

**PowerShell:**

```powershell
cd "C:\Users\RANJITH JEYARAMAN\OneDrive\Desktop\pythontask\finaltask\loan_approval_project"
python --version
```

**Command Prompt (CMD):**

```bat
cd /d "C:\Users\RANJITH JEYARAMAN\OneDrive\Desktop\pythontask\finaltask\loan_approval_project"
python --version
```

### Step 2 — Install the required packages

**PowerShell and CMD (same command):**

```bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> 💡 **If `pip install ...` gives a permission or Application Control error**, always use the `python -m pip ...` form shown above. On Windows, `pip.exe` can be blocked by security policy while `python -m pip` works normally.

**Optional but recommended — virtual environment:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # PowerShell
:: .\.venv\Scripts\activate.bat     # CMD
python -m pip install -r requirements.txt
```

### Step 3 — Check the installation

```bat
python -c "import pandas, numpy, matplotlib, sklearn, mlxtend, streamlit, joblib; print('All imports OK')"
python -m py_compile data_preprocessing.py knn.py naive_bayes.py fp_growth.py linear_regression.py model_comparison.py app.py
```

If both commands finish without errors, you are ready.

---

## 5. How to Run

### 5.1 Quick start (models are already trained and included)

```powershell
streamlit run app.py
```

If `streamlit` is not recognised as a command, use:

```powershell
python -m streamlit run app.py
```

Streamlit opens the dashboard in your browser at **http://localhost:8501**. Press `Ctrl + C` in the terminal to stop the server.

### 5.2 Run the full pipeline from scratch (recommended order)

Run these commands from the project folder in this order. Every script is self-contained and prints its own results.

| Order | Command | What it does | Saves |
|---|---|---|---|
| 1 | `python data_preprocessing.py` | Shows the raw dataset, missing-value counts, duplicates removed, filter/sort examples, the 80/20 split, training-only fill values, and one validated applicant | nothing (prints only) |
| 2 | `python knn.py` | Trains KNN (k = 5) and evaluates it on the test set | `models/knn_model.pkl` |
| 3 | `python naive_bayes.py` | Trains GaussianNB and CategoricalNB, compares them, saves both + the selected variant | `models/naive_bayes_model.pkl` |
| 4 | `python fp_growth.py` | Mines association rules from the 491 training applications and shows top rules + rules matching the sample applicant | nothing (app recomputes rules live) |
| 5 | `python linear_regression.py` | Trains Linear Regression for `LoanAmount`, prints R²/MAE/RMSE and the learned equation | `models/linear_regression_model.pkl` |
| 6 | `python model_comparison.py` | Trains everything again, compares all models on the test set, selects the best classifier | all three `.pkl` files |
| 7 | `streamlit run app.py` | Launches the LoanIQ dashboard | — |

> ℹ️ **Is step 6 required?** If you already have the included `.pkl` files, `streamlit run app.py` works immediately. The app loads the `.pkl` files and recomputes FP-Growth and the test metrics live from the training/test split. Running `python model_comparison.py` is the one-command way to retrain everything from scratch.
>
> 🔁 **Reproducibility:** the split uses `random_state=42` and `stratify=y`, and all models use fixed settings, so retraining produces the same metrics shown in this README.

---

## 6. Dashboard Pages and Charts

The dashboard uses a custom navy/teal/gold theme with a fixed sidebar (it collapses to a top menu on narrow screens). **Every number, chart and prediction is calculated from the data and saved models.**

| Page | What you can see and do |
|---|---|
| 🏠 **Home** | Project introduction, objective, dataset overview, explanations of the four algorithms and the end-to-end workflow, safety disclaimer |
| 📊 **Dataset Analysis** | KPI cards (raw records, columns, missing cells, clean records), **Dataset Preview** with an All/Approved/Rejected filter and cleaned-CSV download, **Missing Values & Cleaning** table (with training fill values) + missing-values chart, **Basic Statistics** (numerical summary, approval rate by category, train/test split card), and **Filter & Sort** (minimum total income slider, credit-history dropdown Good/Poor/Any, filtered table, and a top-10 table sorted by income with `sort_values`) |
| 🤖 **Machine Learning Models** | Actual test results for KNN, GaussianNB and CategoricalNB (metrics table, confusion matrices), the selected classifier highlight, Linear Regression metrics + predicted-vs-actual chart + learned equation + coefficient chart, FP-Growth rule visual and plain-language rule explanations, and a beginner comparison of classification vs regression vs association mining |
| 🧾 **Loan Prediction** | The 10-field applicant form (with sample profiles to try). After submitting, shows: agreement/disagreement banner, KNN card with neighbour votes, Naive Bayes card (selected variant) with probability, a separate Linear Regression loan estimate, FP-Growth patterns matching this applicant, test-metric comparison table, and a clear disclaimer. Results stay visible when you switch pages and come back |
| 📈 **Analytics Dashboard** | Property-area filter (All / Urban / Semiurban / Rural), KPI cards, data-driven insight cards (credit history, education, income), approval status bar, income-vs-loan scatter, education pie, credit-history grouped bar, loan-amount histogram, income-by-status chart and table, precision/recall/F1 comparison, model accuracy comparison bar, and the best-model summary |

### The 7 required charts

| # | Chart | Where to find it | Builder function in `app.py` |
|---|---|---|---|
| 1 | **Loan status bar chart** (Approved vs Rejected counts and percentages) | Analytics Dashboard → "Approval statistics and credit history" | `fig_loan_status_bar()` |
| 2 | **Income vs loan scatter** (total monthly income vs `LoanAmount`, log x-axis, coloured by status) | Analytics Dashboard → "Income and education analysis" | `fig_income_loan_scatter()` |
| 3 | **Education pie chart** (Graduate vs Not Graduate among approved applications) | Analytics Dashboard → "Income and education analysis" | `fig_education_pie()` |
| 4 | **Credit-history grouped bar chart** (Approved vs Rejected counts for credit history 0 and 1) | Analytics Dashboard → "Approval statistics and credit history" | `fig_credit_history_bar()` |
| 5 | **Model accuracy comparison bar chart** (KNN, GaussianNB, CategoricalNB test accuracy, selected model highlighted) | Analytics Dashboard → "Model evaluation charts" | `fig_model_accuracy()` |
| 6 | **Loan-amount histogram** (overlapping Approved/Rejected distributions with overall mean line) | Analytics Dashboard → "Loan amount distribution and income summary" | `fig_loan_amount_histogram()` |
| 7 | **FP-Growth rules visual** (top 5 approval + top 5 rejection rules; bar length = confidence, label = lift) | Machine Learning Models → "3 · FP-Growth: association rules" | `fig_fp_rules()` |

**Bonus charts (4):** missing-values bar chart (Dataset Analysis), precision/recall/F1 comparison (Analytics), Linear Regression actual-vs-predicted scatter and top coefficients bar chart (Machine Learning Models), average total income by loan outcome (Analytics).

---

## 7. Data Preprocessing and Leakage Prevention

All data preparation lives in `data_preprocessing.py`.

### 7.1 Pandas operations demonstrated

| Requirement | Where it happens |
|---|---|
| `pd.read_csv()` | `load_data()` |
| Display dataset | `data_preprocessing.py` prints `raw_data.head()`; Dataset Analysis shows the raw table |
| `isnull()` | `data_preprocessing.py` prints `raw_data.isnull().sum()`; Dataset Analysis builds the missing-values table and chart |
| `fillna()` | `fill_missing_values()` demonstrates filling with training medians/modes; inside every model pipeline `SimpleImputer` fills using **training-only** statistics and is applied to both train and test |
| `drop_duplicates()` | `clean_data()` |
| `LabelEncoder` / `OneHotEncoder` / `OrdinalEncoder` | `OneHotEncoder` for KNN, GaussianNB and Linear Regression; `OrdinalEncoder` + `KBinsDiscretizer` for CategoricalNB. Target `Y`/`N` is mapped to `1`/`0` with `Series.map()` (a transparent equivalent of `LabelEncoder` for a binary target) and decoded with `STATUS_LABELS` |
| Filter applicants by income & credit history | `filter_applicants(data, min_total_income=3000, credit_history=1)` — used for the **Filter & Sort** demo only |
| Sort applicants | `sort_applicants(data, ascending=False)` — sorts by `ApplicantIncome` and `LoanAmount` |
| Separate X and y | `separate_features_target(data)` |
| `train_test_split()` | `split_data(data)` with `test_size=0.20`, `random_state=42`, `stratify=y` |

> ⚠️ **Why the filter is not used for training:** keeping only applicants with income ≥ 3000 and good credit would delete most rejected examples and bias the model. The filter exists to practise pandas filtering; the models learn from **all** 614 cleaned applications.

### 7.2 Preventing data leakage (the most important rule)

**Data leakage** means information from the test set accidentally influences training, which makes test scores look better than they really are.

This project prevents it like this:

1. **Split first, preprocess later.** `clean_data()` removes duplicates and strips text, but **does not fill missing values**. The 80/20 stratified split happens on the still-unfilled data.
2. **Training-only statistics.** Medians (numbers), modes (categories), scaler means/standard deviations, bin edges, and category lists are all learned **only from the 491 training rows**. They are then applied unchanged to the 123 test rows.
3. **Everything lives inside a `Pipeline`.** The imputer, scaler, encoder, binner and model are one object. When you call `pipeline.fit(X_train, y_train)`, scikit-learn can only see `X_train`. When you call `pipeline.predict(X_test)`, it reuses the training-fitted preprocessing. The saved `.pkl` files contain the fitted preprocessing too, so the form's one-row input goes through exactly the same steps.
4. **Never train on test data.** `evaluate_saved_models()` only calls `.predict()` on the test split. No model is fitted there.
5. **FP-Growth uses training data only.** `prepare_training_transactions()` splits first, fills the training features with training-only fill values, and builds baskets from the 491 training applications only.
6. **Regression never sees its target as an input.** `LoanAmount` is the target of Linear Regression and is excluded from its features. Rows with a missing `LoanAmount` are dropped **for regression training/evaluation only**, never invented.
7. **Display-only filling.** `prepare_display_data()` fills missing values using whole-dataset statistics **only for descriptive charts and tables**. It is never passed to a model. This is stated on the Analytics page as well.

### 7.3 Missing values and training fill values

| Column | Raw missing | Handling | Value learned from training split |
|---|---|---|---|
| `Loan_ID` | 0 | Identifier — not a model feature | — |
| `Gender` | 13 | Not a model feature (not on the form) | — |
| `Married` | 3 | Mode (most frequent) | `Yes` |
| `Dependents` | 15 | Mode | `0` |
| `Education` | 0 | Mode | `Graduate` |
| `Self_Employed` | 32 | Mode | `No` |
| `ApplicantIncome` | 0 | Median | `3,859.0` |
| `CoapplicantIncome` | 0 | Median | `1,032.0` |
| `LoanAmount` | 22 | Median | `128.0` (thousand) |
| `Loan_Amount_Term` | 14 | Median | `360.0` (months) |
| `Credit_History` | 50 | Median | `1.0` (good) |
| `Property_Area` | 0 | Mode | `Semiurban` |
| `Loan_Status` | 0 | Target (not a feature) | — |

Total raw missing cells = **149**; missing cells across the 10 model features = **136** (113 in the training rows, 23 in the test rows). After the pipelines run, there are **0** missing model inputs.

### 7.4 Train / test split

| Split | Rows | Share | Approval rate | Missing cells in the 10 features |
|---|---|---|---|---|
| Training | 491 | 80% | 68.64% | 113 (filled from training statistics inside each pipeline) |
| Testing | 123 | 20% | 69.11% | 23 (filled using training statistics inside each pipeline) |

The split is **stratified**, so both parts keep almost the same Approved/Rejected ratio as the full dataset (68.7%).

### 7.5 Features used and excluded

| Used in the models (10 form fields) | Excluded |
|---|---|
| `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History` (numerical) | `Loan_ID` — a row identifier with no predictive meaning |
| `Married`, `Dependents`, `Education`, `Self_Employed`, `Property_Area` (categorical) | `Gender` — not collected by the project form, so excluded from the features as well as the form |

### 7.6 Preprocessing inside each pipeline

| Model | Numerical columns | Categorical columns |
|---|---|---|
| KNN | `SimpleImputer(median)` → `StandardScaler()` | `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore")` |
| GaussianNB | same as KNN (scaled + one-hot) | same as KNN |
| CategoricalNB | `SimpleImputer(median)` → `KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="uniform", subsample=None)` | `SimpleImputer(most_frequent)` → `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)` → `SimpleImputer(most_frequent)` |
| Linear Regression | `SimpleImputer(median)` only (no scaling, so coefficients stay readable in original units) | `SimpleImputer(most_frequent)` → `OneHotEncoder(drop="first", handle_unknown="ignore")` |

**Why StandardScaler for KNN?** Income is in thousands while `Credit_History` is 0 or 1. Without scaling, income would dominate the distance calculation and neighbours would be chosen almost only by income.

**Why KBinsDiscretizer for CategoricalNB?** `CategoricalNB` expects discrete category codes, not continuous numbers. Each numerical column is converted into 5 equal-width bins (codes 0–4), turning every feature into a category. `subsample=None` makes bin edges deterministic and avoids sampling warnings.

**What about unknown categories?** The form only offers the training categories, and the encoders are configured defensively (`handle_unknown="ignore"` or fallback to the most frequent training code) so an unseen value can never crash the pipeline.

---

## 8. Algorithms Explained for Beginners

### 8.1 K-Nearest Neighbors (KNN) — `knn.py`

**Idea:** KNN does not learn a formula. It memorises the training applicants. To predict a new applicant, it measures how "close" that applicant is to every training applicant (after scaling), picks the **5 closest** (`n_neighbors=5`), and lets them vote.

- 4 of 5 neighbours approved → predict **Approved**, approval probability = 4/5 = **80%**.
- 0 of 5 neighbours approved → predict **Rejected**, approval probability = **0%**.

**In this project:** a single `Pipeline` holds `ColumnTransformer` (imputation + scaling + one-hot encoding) followed by `KNeighborsClassifier(n_neighbors=5)`. It is saved to `models/knn_model.pkl`.

**Actual test performance:** accuracy **85.37%**, precision **84.54%**, recall **96.47%**, F1 **0.9011**.

---

### 8.2 Naive Bayes — `naive_bayes.py`

**Idea:** Naive Bayes uses **Bayes' theorem** to ask: *"Given these applicant details, what is the probability of approval?"*

```text
P(Approved | details)  ∝  P(Approved) × P(detail 1 | Approved) × P(detail 2 | Approved) × ...
```

It is called **"naive"** because it assumes the features are conditionally independent given the class (for example, that Education and Income give separate, non-overlapping evidence). That assumption is not fully true in real life, yet the method works well in practice and is very fast.

Two versions are trained and compared:

| Variant | How it sees the features | Why |
|---|---|---|
| **GaussianNB** | Scaled numerical features + one-hot encoded categories, assuming each feature is roughly bell-shaped (Gaussian) per class | Simple, standard Naive Bayes for continuous features |
| **CategoricalNB** | Numbers converted to 5 bins + categories encoded as integer codes; learns a probability for each category value | Matches the discrete / categorical nature of most loan fields |

**How the variant is chosen:** both are fitted on the training split only, both are evaluated on the test split, and the one with the better `(F1, accuracy, recall)` wins. **CategoricalNB wins** (F1 0.9081 vs GaussianNB 0.8962).

**What is saved:** `models/naive_bayes_model.pkl` is a dictionary:

```python
{
    "selected_name": "CategoricalNB",
    "selected_model": <fitted CategoricalNB Pipeline>,
    "models": {"GaussianNB": <fitted Pipeline>, "CategoricalNB": <fitted Pipeline>},
}
```

This lets the dashboard show real test metrics for **both** variants while always using the selected one for the form's Naive Bayes prediction.

**Actual test performance:**

- GaussianNB: accuracy **84.55%**, precision **83.67%**, recall **96.47%**, F1 **0.8962**
- CategoricalNB: accuracy **86.18%**, precision **84.00%**, recall **98.82%**, F1 **0.9081** ✅ selected

---

### 8.3 FP-Growth association-rule mining — `fp_growth.py`

**Important:** FP-Growth is **not a classifier**. It does not predict Approved/Rejected for a new applicant, it is **not** compared using accuracy, and it is not one of the "competing" classifiers. It is a pattern-discovery method.

**Step 1 — Turn each applicant into a shopping basket (transaction).** Every training application becomes a set of items:

| Feature | Items |
|---|---|
| Total monthly income (`ApplicantIncome + CoapplicantIncome`) | `Low_Income` (< 3,000), `Medium_Income` (3,000–5,999), `High_Income` (≥ 6,000) |
| Loan amount (thousands) | `Small_Loan` (< 100), `Medium_Loan` (100–160), `Large_Loan` (> 160) |
| Credit history | `Credit_Good` (1) or `Credit_Bad` (0) |
| Education | `Graduate` or `Not_Graduate` |
| Employment | `Salaried` (`Self_Employed = No`) or `Self_Employed` (`Yes`) |
| Marital status | `Married` or `Unmarried` |
| Dependents | `Dependents_0` or `Has_Dependents` |
| Property area | `Semiurban`, `Urban`, `Rural` |
| Historical outcome | `Approved` or `Rejected` (added only when mining, never used as an applicant item) |

**Step 2 — FP-Growth finds frequent itemsets.** `TransactionEncoder` converts baskets to a 0/1 table, then `mlxtend.frequent_patterns.fpgrowth()` finds all combinations that appear in at least **5%** of the 491 training baskets.

**Step 3 — Turn itemsets into rules and keep the useful ones.** `association_rules()` computes the metrics; the project keeps rules that:

- have **confidence ≥ 0.75**,
- have **lift > 1.0** (positive association),
- have a single outcome (`Approved` or `Rejected`) as the consequent,
- do **not** use an outcome item as a condition,
- have at most **3 conditions** for display (short, readable rules).

**Reading the three measures:**

| Measure | Plain meaning | Example: Good Credit + Medium Loan + Semiurban → Approved |
|---|---|---|
| **Support** | How common the whole pattern is among training applications | 15.3% of 491 ≈ 75 applicants |
| **Confidence** | When the conditions hold, how often the outcome happens | 91.5% of matching applicants were approved |
| **Lift** | Confidence ÷ base approval rate. Lift > 1 means the pattern predicts the outcome better than chance | 1.33 (33% better than the base rate) |

**Mined from the training split only:** 491 transactions, 21 distinct items, **2,473 frequent itemsets**, **511 outcome rules** of all lengths, and **137 concise rules** (≤ 3 conditions).

**Top 5 approval rules (ranked by lift, then confidence, then support):**

| Rule | Support | Confidence | Lift |
|---|---|---|---|
| Good Credit History + Medium Loan (100–160k) + Semiurban Area → Approved | 15.3% | 91.5% | 1.33 |
| Good Credit History + Married + Semiurban Area → Approved | 19.3% | 88.0% | 1.28 |
| Good Credit History + Medium Income (3,000–5,999) + Medium Loan (100–160k) → Approved | 26.3% | 87.8% | 1.28 |
| Good Credit History + Medium Income (3,000–5,999) + Semiurban Area → Approved | 15.5% | 87.4% | 1.27 |
| Good Credit History + No Dependents + Semiurban Area → Approved | 16.9% | 86.5% | 1.26 |

**Top 5 rejection rules:**

| Rule | Support | Confidence | Lift |
|---|---|---|---|
| Poor Credit History + Medium Loan (100–160k) + Married → Rejected | 5.3% | 96.3% | 3.07 |
| Poor Credit History + Medium Loan (100–160k) → Rejected | 7.1% | 94.6% | 3.02 |
| Poor Credit History + No Dependents → Rejected | 7.1% | 94.6% | 3.02 |
| Poor Credit History + Medium Income (3,000–5,999) → Rejected | 6.9% | 94.4% | 3.01 |
| Poor Credit History + Medium Income (3,000–5,999) + Salaried → Rejected | 6.7% | 94.3% | 3.01 |

**How the form uses FP-Growth:** the applicant's 10 values are converted into the same 8-item basket, and every rule whose conditions are a **subset** of that basket is an exact match. The dashboard shows up to **6** best matches (most specific first, then highest confidence/lift) with a plain-language note that *association is not causation*. If no rule matched, it would fall back to showing the strongest general patterns.

---

### 8.4 Linear Regression — `linear_regression.py`

**Important:** Linear Regression is **not** an approval classifier. It answers a different question: *"Based on this applicant profile, what `LoanAmount` (in thousands) would a straight-line model expect?"*

- **Target (`Y`):** `LoanAmount` in thousands.
- **Inputs:** `ApplicantIncome`, `CoapplicantIncome`, `Loan_Amount_Term`, `Credit_History`, `Married`, `Dependents`, `Education`, `Self_Employed`, `Property_Area`. **`LoanAmount` itself is never an input.**
- **Rows used:** only rows where `LoanAmount` is known — **471 training rows** and **121 test rows**. Missing target values are excluded, never invented.
- **Why no scaling?** Keeping original units makes coefficients readable: `+0.0083 × ApplicantIncome` means roughly +0.0083 thousand (≈ ₹8) of predicted loan per extra unit of monthly income.
- **Encoding:** `OneHotEncoder(drop="first")`, so one category per feature is the baseline: `Married = No`, `Dependents = 0`, `Education = Graduate`, `Self_Employed = No`, `Property_Area = Rural`.

**Learned equation (Y = mx + c), rounded as shown in the dashboard:**

```text
Predicted LoanAmount (thousand) =
    29.95
  + 0.0083 × ApplicantIncome
  + 0.0090 × CoapplicantIncome
  + 0.1241 × Loan_Amount_Term
  + 7.9989 × Credit_History
  + 15.3741 × (Married = Yes)
  + 2.0398 × (Dependents = 1) + 3.8063 × (Dependents = 2) + 3.6583 × (Dependents = 3+)
  - 11.4917 × (Education = Not Graduate)
  + 21.4149 × (Self_Employed = Yes)
  - 1.9065 × (Property_Area = Semiurban) - 9.7657 × (Property_Area = Urban)
```

**Actual test performance (121 rows):**

| Metric | Value | Meaning |
|---|---|---|
| **R²** | **0.1114** | The model explains only about 11% of the variation in loan amounts — a weak linear fit |
| **MAE** | **43.22 thousand** | On average, predictions are off by about 43 thousand |
| **RMSE** | **74.81 thousand** | Punishes large errors more heavily than MAE |

**Honest interpretation:** R² = 0.11 is low. The requested loan amount is only weakly related to the other features in a straight line, so this output is a **rough numerical estimate only**. It is **never** used to approve or reject an application.

---

### 8.5 How the best classifier is selected — `model_comparison.py`

The selection rule is fixed in advance and uses **actual test performance only**:

1. Highest **F1-score** (balances precision and recall),
2. then highest **accuracy**,
3. then highest **recall** for the Approved class.

The same rule chooses between `GaussianNB` and `CategoricalNB`.

**Why not accuracy alone?** About 69% of test applications are Approved. A lazy model that always predicts "Approved" would already score about 69% accuracy while being useless for spotting rejections. F1-score forces the model to balance catching approvals (recall) with not approving too many rejected applications (precision).

**Result:** **CategoricalNB** wins with F1 **0.9081** and accuracy **86.18%**.

---

## 9. Actual Results (Verified)

All numbers below come from running the saved models on the **untouched 123-row test split** (`test_size=0.20`, `random_state=42`, `stratify=y`). Positive class = **Approved**. Nothing is hard-coded.

### 9.1 Classification results

| Model | Accuracy | Precision | Recall | F1-score | Selected? |
|---|---|---|---|---|---|
| KNN (k = 5) | 0.8537 (85.37%) | 0.8454 (84.54%) | 0.9647 (96.47%) | 0.9011 | — |
| GaussianNB | 0.8455 (84.55%) | 0.8367 (83.67%) | 0.9647 (96.47%) | 0.8962 | — (other NB variant) |
| **CategoricalNB** | **0.8618 (86.18%)** | **0.8400 (84.00%)** | **0.9882 (98.82%)** | **0.9081** | ✅ **SELECTED** |

### 9.2 Confusion matrices (rows = actual, columns = predicted)

| Model | | Predicted Rejected | Predicted Approved |
|---|---|---|---|
| **KNN (k = 5)** | Actual Rejected | 23 (TN) | 15 (FP) |
| | Actual Approved | 3 (FN) | 82 (TP) |
| **GaussianNB** | Actual Rejected | 22 (TN) | 16 (FP) |
| | Actual Approved | 3 (FN) | 82 (TP) |
| **CategoricalNB** | Actual Rejected | 22 (TN) | 16 (FP) |
| | Actual Approved | 1 (FN) | 84 (TP) |

**How to read this:** the test set has 85 actually approved and 38 actually rejected applications. CategoricalNB caught **84 of 85** approved applications (only 1 false rejection) but also approved **16 of 38** applications that were actually rejected. That is the trade-off behind its high recall (98.82%) and moderate precision (84.00%). The difference between the top three models is small — only a few test applications — so CategoricalNB should be described as *best on this test split*, not as universally superior.

### 9.3 Metric definitions in one line each

- **Accuracy:** fraction of all test predictions that were correct.
- **Precision:** of applications predicted Approved, the fraction that were truly approved. (Low precision → false approvals.)
- **Recall:** of applications that were truly approved, the fraction the model caught. (Low recall → missed approvals.)
- **F1-score:** harmonic mean of precision and recall (2PR / (P + R)); high only when both are good.
- **Confusion matrix:** table of Actual vs Predicted counts: TN, FP, FN, TP as shown above.

### 9.4 Linear Regression results (121 test rows with known `LoanAmount`)

| Metric | Value |
|---|---|
| Train rows used | 471 |
| Test rows used | 121 |
| Intercept (c) | 29.95 |
| R² | 0.1114 |
| MAE | 43.22 thousand |
| RMSE | 74.81 thousand |
| Target | `LoanAmount` (thousands) — **not** Approved/Rejected |

### 9.5 FP-Growth summary (training split only)

| Item | Value |
|---|---|
| Transactions mined | 491 |
| Distinct items | 21 |
| Minimum support / confidence | 0.05 (5%) / 0.75 (75%) |
| Lift filter | > 1.0 |
| Frequent itemsets | 2,473 |
| Outcome rules (all antecedent lengths) | 511 |
| Concise rules shown (≤ 3 conditions) | 137 |
| Top approval pattern | Good Credit + Medium Loan + Semiurban → Approved (confidence 91.5%, support 15.3%, lift 1.33) |
| Top rejection pattern | Poor Credit + Medium Loan + Married → Rejected (confidence 96.3%, support 5.3%, lift 3.07) |

---

## 10. Sample Inputs and Outputs

### 10.1 The 10 form inputs

| # | Form field | Input type / allowed values | Default | Notes |
|---|---|---|---|---|
| 1 | Applicant Income (monthly) | number, 100 – 1,000,000 | 5,000 | Training range: 150 – 81,000 |
| 2 | Co-applicant Income (monthly) | number, 0 – 1,000,000 | 1,500 | Use 0 if there is no co-applicant |
| 3 | Loan Amount (thousands) | number, 1 – 5,000 | 120 | 120 means 120,000. Training range: 9 – 700 |
| 4 | Loan Amount Term (months) | number, 12 – 600 | 360 | 360 months = 30 years |
| 5 | Credit History | `Good (1) - past loans repaid` / `Poor (0) - past repayment issues` | Good (1) | Mapped to `Credit_History` = 1 / 0 |
| 6 | Education | `Graduate` / `Not Graduate` | Graduate | |
| 7 | Employment Status | `Salaried` / `Self-Employed` | Salaried | Salaried → `Self_Employed = No`; Self-Employed → `Yes` |
| 8 | Marital Status | `Married` / `Unmarried` | Married | Married → `Married = Yes`; Unmarried → `No` |
| 9 | Number of Dependents | `0`, `1`, `2`, `3+` | 1 | |
| 10 | Property Area | `Semiurban`, `Urban`, `Rural` | Semiurban | |

`Gender` is intentionally **not** asked, matching the model features.

### 10.2 Sample Input 1 — the default applicant

**Input:**

| Field | Value |
|---|---|
| Applicant Income | 5,000 |
| Co-applicant Income | 1,500 |
| Loan Amount | 120 (thousand) |
| Loan Amount Term | 360 months |
| Credit History | Good (1) |
| Education | Graduate |
| Employment Status | Salaried |
| Marital Status | Married |
| Number of Dependents | 1 |
| Property Area | Semiurban |

**Output shown by the dashboard after clicking "Predict Loan Application":**

```text
Both classifiers agree: Approved.
The selected model, Naive Bayes (CategoricalNB) (best test F1 = 0.9081),
predicts Approved with an estimated approval probability of 88.4%.

CLASSIFIER 1 · K-NEAREST NEIGHBORS
  KNN (k = 5)                    Approved — 80.0% approval probability
  4 of the 5 nearest training applicants were approved and 1 was rejected.

CLASSIFIER 2 · NAIVE BAYES (CATEGORICALNB)   [SELECTED MODEL]
  Naive Bayes · CategoricalNB    Approved — 88.4% approval probability
  (88.36% before rounding; estimated rejection probability 11.6%)

REGRESSION · SEPARATE NUMERICAL ESTIMATE (not an approval vote)
  Linear Regression · Y = mx + c
  Requested amount : 120.0 thousand
  Expected amount  : 153.21 thousand  (≈ 153,208 in dataset units)
  Difference       : +33.21 thousand  (predicted is above the request; test R² = 0.11)

FP-GROWTH PATTERNS RELEVANT TO THIS APPLICANT
  Basket: High Income (6,000+) · Medium Loan (100-160k) · Good Credit History ·
          Graduate · Salaried · Married · Has Dependents · Semiurban Area
  Exact matched rules: shown in a table (6 matches for this profile, up to 6 shown);
  strongest pattern: Good Credit + Medium Loan (100-160k) + Semiurban Area -> Approved
  (confidence 91.5%, support 15.3%, lift 1.33)

Important disclaimer: educational prediction only — not a bank approval.
```

**Reading the output:** KNN says 4 of the 5 most similar training applicants were approved (80%). Naive Bayes estimates 88.36% approval from category frequencies. Linear Regression does **not** vote — it merely estimates that a typical loan for this profile would be about 153 thousand, which is 33 thousand more than the 120 thousand requested. FP-Growth shows historical patterns that contain all of this applicant's items; these are associations, not a decision.

### 10.3 More sample profiles (verified outputs)

| Profile | Inputs (Income / Co-income / Loan / Term / Credit / Education / Employment / Marital / Dependents / Area) | KNN | Naive Bayes (CategoricalNB) | Linear Regression | FP-Growth matches |
|---|---|---|---|---|---|
| **Poor credit** | 5,000 / 1,500 / 120 / 360 / **Poor** / Graduate / Salaried / Married / 1 / Semiurban | Rejected — approval prob. 0.0% | Rejected — approval prob. 19.5% | 145.21 thousand | 6 |
| **Low-income self-employed** | 1,800 / 0 / 90 / 360 / Good / **Not Graduate** / **Self-Employed** / **Unmarried** / **0** / **Rural** | Approved — 80.0% | Approved — 61.9% | 107.54 thousand | 3 |
| **High-income family, large loan** | 12,000 / 3,000 / 250 / 360 / Good / Graduate / Salaried / Married / **2** / **Urban** | Approved — 100.0% | Approved — 83.1% | 218.83 thousand | 6 |
| **Classifiers disagree** | 5,000 / 1,500 / 120 / 360 / Good / **Not Graduate** / Salaried / Married / 1 / **Rural** | **Rejected** — approval prob. 40.0% | **Approved** — approval prob. 68.8% | 143.62 thousand | 6 |

**When classifiers disagree:** the dashboard shows a warning banner: *"The classifiers disagree. KNN predicts Rejected while Naive Bayes (CategoricalNB) predicts Approved. The selected model, Naive Bayes (CategoricalNB) … leans Approved. Disagreement is a signal to review the application manually rather than trust either single output."* This is an intentional feature — the app never hides disagreement.

### 10.4 Sample command-line outputs

The scripts print similar results when run directly. Key sample lines:

```text
# python knn.py
Sample applicant prediction:
  KNN (k=5): Approved (approval probability = 80.00%)

# python naive_bayes.py
Selected Naive Bayes variant: CategoricalNB
Sample applicant prediction:
  Naive Bayes (CategoricalNB): Approved (approval probability = 88.36%)

# python linear_regression.py
Sample applicant numerical prediction:
  Requested LoanAmount          : 120.0 thousand
  Predicted expected LoanAmount : 153.21 thousand
  (This is a numerical estimate, not an approval decision.)

# python fp_growth.py
Sample applicant basket:
  High Income (6,000+), Medium Loan (100-160k), Good Credit History, Graduate,
  Salaried, Married, Has Dependents, Semiurban Area
Relevant FP-Growth patterns for the sample applicant:
  Good Credit History + Medium Loan (100-160k) + Semiurban Area -> Approved (confidence 91.5%, lift 1.33)
  ... (more matching rules)
```

---

## 11. Invalid-Input Handling

Invalid input is blocked at **two layers**: the Streamlit form (first line of defence) and the Python validation function (second line of defence).

### Layer 1 — The form

- **Number inputs** have hard `min_value` / `max_value` limits: Applicant Income 100–1,000,000; Co-applicant Income 0–1,000,000; Loan Amount 1–5,000; Loan Amount Term 12–600. Values outside these ranges cannot be submitted — the widget rejects them and the form keeps safe defaults. (Verified with Streamlit's AppTest: setting term = 6, loan = 0, co-applicant = −500 and income = 50 and submitting left the valid defaults unchanged.)
- **Dropdowns** only offer valid categories (Good/Poor credit, Graduate/Not Graduate, Salaried/Self-Employed, Married/Unmarried, 0/1/2/3+, Semiurban/Urban/Rural), so misspelled or unknown categories cannot be selected.
- The form is an `st.form`, so predictions only run when you press **Predict Loan Application**.

### Layer 2 — `create_applicant_dataframe()` in `data_preprocessing.py`

Every value is validated again before it reaches any model. If something is invalid, the function raises a `ValueError` with a clear message; `app.py` catches it, clears any old result, and displays **`Invalid input: <reason>`** with `st.error()`.

| Invalid example | Error message |
|---|---|
| Applicant Income = 0 or −500 | `Applicant Income must be greater than 0.` |
| Applicant Income = `"abc"` or empty | `Applicant Income must be a valid number.` |
| Applicant Income = `NaN` or `inf` | `Applicant Income must be a finite number.` |
| Applicant Income = `True` | `Applicant Income must be a number, not True/False.` |
| Co-applicant Income = −1 | `Co-applicant Income must be at least 0.` |
| Loan Amount = 0 or −100 | `Loan Amount must be greater than 0.` |
| Loan Amount Term = 6 | `Loan Amount Term must be at least 12.` |
| Loan Amount Term = 601 | `Loan Amount Term must be at most 600.` |
| Loan Amount Term = `"30 years"` | `Loan Amount Term must be a valid number.` |
| Credit History = 2, `"Good"` or `True` | `Credit History must be 1 (good) or 0 (poor).` |
| Education = `"Masters"` | `Invalid Education value 'Masters'. Allowed values: Graduate, Not Graduate.` |
| Employment = `"Freelancer"` (→ `Self_Employed`) | `Invalid Self_Employed value 'Freelancer'. Allowed values: No, Yes.` |
| Marital = `"Maybe"` | `Invalid Married value 'Maybe'. Allowed values: No, Yes.` |
| Dependents = `"4"` | `Invalid Dependents value '4'. Allowed values: 0, 1, 2, 3+.` |
| Property Area = `"Suburb"` | `Invalid Property_Area value 'Suburb'. Allowed values: Rural, Semiurban, Urban.` |

**Valid boundary values** are accepted: income = 100, co-applicant = 0, loan = 1, term = 12, dependents = `3+`, credit = 0; and the upper limits income = 1,000,000, loan = 5,000, term = 600.

### Other edge cases handled

| Situation | What happens |
|---|---|
| Missing values in the uploaded/loaded training data | Filled inside each pipeline using training-only medians/modes; never crashes |
| Unknown category reaches a pipeline | KNN/GaussianNB/LR ignore it via `handle_unknown="ignore"`; CategoricalNB encodes it as `NaN` then fills the most frequent training code |
| One of the `.pkl` files is missing | The dashboard shows a warning card telling you to run `python model_comparison.py`; `evaluate_saved_models()` raises a clear `FileNotFoundError` |
| `dataset/loan_data.csv` is missing | `pd.read_csv()` raises `FileNotFoundError` — restore the dataset file |
| No FP-Growth rule matches an applicant | The dashboard falls back to showing two strongest general approval patterns and two rejection patterns |
| Blank prediction form (before first submit) | A caption explains the default sample applicant; no prediction is shown until you press the button |
| Decimals in income fields | Accepted (converted to float); dataset units are kept |

---

## 12. Limitations and Responsible Use

1. **Small, old, public dataset (614 rows).** The Kaggle Loan Prediction dataset is a small historical teaching dataset. It is not representative of today's applicants, other countries, other lenders, or current economic conditions. 614 rows is small for machine learning.
2. **Single train/test split.** Metrics come from one stratified 80/20 split (123 test rows). A few applications changing side can move accuracy by a percentage point or two. No cross-validation or systematic hyperparameter tuning was done, and the difference between the top three classifiers is only ~1–2 test cases.
3. **Class imbalance.** About 69% of applications are approved. All models lean towards approving (recall 96–99%, precision ~84%). CategoricalNB would approve **16 of 38** test applicants who were actually rejected. In a real lending setting, false approvals are costly and require human review.
4. **Missing real-world factors.** The models see only 10 simplified fields. Real lenders also check credit scores, verified income and documents, existing debts, employment history, collateral, loan purpose, interest rate, fraud indicators and much more.
5. **Excluded `Gender`.** The form does not collect Gender, so it is excluded from the features. This avoids using a sensitive attribute in the prediction, but it also means the project does not study or claim gender fairness. Other potential biases (income, property area, education) remain in the data and may reflect historical inequality.
6. **Probabilities are not calibrated.** KNN probabilities are just neighbour vote shares (0%, 20%, 40%, …) and Naive Bayes probabilities rely on the independence assumption. Treat "88.4%" as a rough model score, **not** a true real-world chance of approval.
7. **Linear Regression is weak here (R² ≈ 0.11).** Its loan-amount estimate has an average error of ~43 thousand; it is a teaching demonstration of regression, not a pricing or approval tool.
8. **FP-Growth shows association, not causation.** Rules like "Good Credit + Medium Loan + Semiurban → Approved (91.5%)" describe co-occurrence in 491 training applications. They do not prove that any characteristic causes approval. Hand-chosen bands and thresholds (5% support, 75% confidence, lift > 1, ≤ 3 conditions, fixed income/loan cut-offs) shape which rules appear.
9. **No guarantee, not advice.** A prediction is not a bank approval or rejection, not a credit score, and not financial advice. Never present it to anyone as a guaranteed loan decision.
10. **Model files are tied to package versions.** The `.pkl` files were created with the versions in `requirements.txt` (scikit-learn 1.6.1, pandas 3.1.2, etc.). Loading them under very different versions may produce warnings or errors — reinstall the pinned versions or retrain with `python model_comparison.py`.

---

## 13. Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `pip : ... cannot be loaded ... Application Control policy` or `pip` is not recognised | Windows blocks `pip.exe` | Use `python -m pip install -r requirements.txt` |
| `ImportError: DLL load failed while importing _traversal` or `_base` (scikit-learn / scipy) | Newer scipy/scikit-learn builds blocked by Application Control on this machine | The project pins `scipy==1.16.3` and `scikit-learn==1.6.1`, which work. Reinstall them: `python -m pip install --force-reinstall scipy==1.16.3 scikit-learn==1.6.1`. If a policy still blocks them, install inside a virtual environment or on a machine without that policy |
| `'streamlit' is not recognized as an internal or external command` | Scripts folder not on PATH | Run `python -m streamlit run app.py` |
| `FileNotFoundError: ... knn_model.pkl` or dashboard says models were not found | Model files missing or deleted | Run `python model_comparison.py` to retrain all models |
| `FileNotFoundError: ... loan_data.csv` | Dataset file missing or renamed | Restore `dataset/loan_data.csv` (public 614-row file). Keep `dataset/` next to `app.py` |
| `Port 8501 is already in use` | Another Streamlit app is running | Stop it, or run `python -m streamlit run app.py --server.port 8502` and open `http://localhost:8502` |
| Browser does not open automatically | Default browser settings | Manually open `http://localhost:8501` |
| `UnicodeEncodeError` or garbled symbols in the terminal when a script prints | Windows console encoding | PowerShell: `$env:PYTHONIOENCODING='utf-8'` then rerun. CMD: `set PYTHONIOENCODING=utf-8`. This only affects console text, not the dashboard |
| `InconsistentVersionWarning` from scikit-learn when loading `.pkl` files | Different scikit-learn version than the one used to train | Install `requirements.txt` exactly, or retrain with `python model_comparison.py` |
| "File change. Rerun" toast in Streamlit | A project file changed while the app was open | Click **Rerun** (or refresh the browser) |
| App is slow the first time a page opens | First-time evaluation, FP-Growth mining and chart drawing (then cached) | Wait a few seconds; later visits use Streamlit's cache |
| `st.pyplot(..., use_container_width=...)` warning after changing Streamlit version | Deprecated argument in older/newer Streamlit | Keep `streamlit==1.68.0` from `requirements.txt` (the app uses `width="stretch"`) |

---

## 14. Reproducibility and Verification

### Determinism

- `TEST_SIZE = 0.20`, `RANDOM_STATE = 42`, `stratify=y` in `data_preprocessing.py`.
- KNN uses `n_neighbors=5`; Naive Bayes uses fixed defaults; Linear Regression is deterministic; FP-Growth uses fixed thresholds.
- Re-running `python model_comparison.py` reproduces the metrics in Section 9.

### Verification performed for this build

| Check | Result |
|---|---|
| `python -m py_compile` on all 7 Python files | Passed |
| All 5 dashboard pages rendered with Streamlit `AppTest` | 0 exceptions, 0 warnings |
| Dataset Analysis missing-values table (`Fill value (train)` column) | All text, Arrow-safe, rendered without warning |
| Model page metrics vs Section 9 | Exact match (86.18%, F1 0.9081, R² 0.1114, MAE 43.22k, RMSE 74.81k, FP-Growth 491 / 2,473 / 511 / 137) |
| Analytics property-area filters (All, Urban, Semiurban, Rural) | 0 exceptions, 0 warnings; KPIs update (All 614, Urban 202, Semiurban 233, Rural 179) |
| Prediction form — 5 profiles (default, poor credit, low-income self-employed, high-income family, disagreement case) | All rendered correctly; agreement and disagreement banners verified; results persist across reruns |
| Backend validation — 21 invalid-input cases + boundary values | Every invalid case raised a clear `ValueError`; boundary values accepted |
| Saved artifacts | `knn_model.pkl` (k = 5), `naive_bayes_model.pkl` (selected CategoricalNB + both variants), `linear_regression_model.pkl` |
| Live Streamlit server smoke test in browser | All 5 pages load, navigation works, default prediction renders KNN 80.0% / CategoricalNB 88.36% / Linear Regression 153.21 thousand, no console errors |

### Quick self-check commands

```bat
python data_preprocessing.py
python model_comparison.py
python -c "import joblib; b=joblib.load('models/naive_bayes_model.pkl'); print('NB selected:', b['selected_name'], '| variants:', list(b['models']))"
python -c "import joblib; k=joblib.load('models/knn_model.pkl'); print('KNN neighbors:', k.named_steps['knn'].n_neighbors)"
streamlit run app.py
```

---

## 15. Quick Revision / Viva Questions

**Q1. What is the target variable and how is it encoded?**
`Loan_Status`. `Y` (Approved) → 1, `N` (Rejected) → 0. Predictions are mapped back with `STATUS_LABELS = {0: "Rejected", 1: "Approved"}`.

**Q2. Why were `Loan_ID` and `Gender` excluded?**
`Loan_ID` is only an identifier with no predictive meaning. `Gender` is not collected by the 10-field form, so it is excluded from the features to keep training and form inputs identical.

**Q3. What is data leakage and how does this project prevent it?**
Leakage is when test-set information influences training. Here the data is split **before** any filling/scaling/encoding; all imputers, scalers, encoders and binning are fitted inside `Pipeline`s on `X_train` only; FP-Growth is mined from training transactions only; evaluation only calls `.predict()` on the test set.

**Q4. Why does KNN need `StandardScaler`?**
KNN uses distance. Without scaling, large-range features such as income would dominate small-range features such as `Credit_History` (0/1), so neighbours would be chosen unfairly.

**Q5. What is "naive" about Naive Bayes, and why are both GaussianNB and CategoricalNB used?**
It assumes features are independent given the class. GaussianNB suits continuous features; CategoricalNB suits discrete categories (numbers are binned into 5 categories). Both are trained and the one with better test F1 is saved as selected.

**Q6. Why is FP-Growth not compared by accuracy?**
FP-Growth is an association-rule miner, not a classifier. It finds patterns measured by support, confidence and lift; it does not output Approved/Rejected predictions for new applicants, so accuracy is meaningless for it.

**Q7. Why is Linear Regression not used to approve or reject loans?**
Its target is the numerical `LoanAmount`, not `Loan_Status`. It predicts an amount (in thousands) with a weak fit (R² ≈ 0.11), so it only gives a rough numerical estimate and is shown separately from the classifiers.

**Q8. Why was CategoricalNB selected, and does that mean it is always the best model?**
It had the highest actual test F1 (0.9081) and accuracy (86.18%) on this split, using the rule F1 → accuracy → recall. It is best **on this 123-row test split**; the margin over KNN (F1 0.9011) is tiny (one test case), so it should not be claimed as universally superior.

**Q9. Why did the models approve 16 applications that were actually rejected?**
The dataset is imbalanced (69% approved) and the models favour high recall (catching approved applicants) over precision. This is a real limitation and a reason predictions must not replace human review.

**Q10. What does lift > 1 mean in FP-Growth?**
Lift = confidence ÷ base rate. Lift 1.33 for *Good Credit + Medium Loan + Semiurban → Approved* means those conditions are associated with approval 33% more often than the overall approval rate. It describes association, not causation.

---

**Built for learning · LoanIQ · AI-Based Loan Approval Prediction System**  
*Model outputs do not guarantee a real loan approval and are not financial advice.*
