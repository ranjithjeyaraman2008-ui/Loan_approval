"""
fp_growth.py
------------
Algorithm 3: FP-Growth for association-rule mining.

IMPORTANT:
    FP-Growth is NOT a classifier.  It does not predict Approved / Rejected
    and it is NOT compared using accuracy.  It searches for frequent patterns
    in loan applications and turns them into rules such as:

        Good Credit History + Medium Loan (100-160k) -> Approved
        support = 15.3%, confidence = 91.5%, lift = 1.33

Meaning of the three rule measures:
    Support    = how often the whole rule appears in the training data.
    Confidence = P(outcome | conditions) - how often the outcome happens when
                 the conditions are true.
    Lift       = confidence / P(outcome).  Lift > 1 means the conditions make
                 the outcome more likely than the base rate.

Beginner-friendly FP-Growth idea:
    1. Turn every applicant into a "shopping basket" (transaction) of items.
    2. FP-Growth builds a compact tree of frequent items and finds itemsets
       that appear in at least min_support of applications.
    3. Association rules are generated from those frequent itemsets.

To avoid data leakage, patterns are mined from the TRAINING split only.
"""

import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

from data_preprocessing import (
    clean_data,
    create_applicant_dataframe,
    fill_missing_values,
    load_data,
    split_data,
)


# ---------------------------------------------------------------------------
# 1. Settings and labels
# ---------------------------------------------------------------------------

MIN_SUPPORT = 0.05        # an itemset must appear in at least 5% of applicants
MIN_CONFIDENCE = 0.75     # a rule must be right at least 75% of the time
MAX_ANTECEDENT_ITEMS = 3  # keep displayed rules short and easy to read

OUTCOME_ITEMS = {"Approved", "Rejected"}

# Simple, fixed bands.  They are based on round numbers and are NOT learned
# from the target, which keeps the pattern mining honest and easy to explain.
INCOME_LOW_LIMIT = 3000
INCOME_HIGH_LIMIT = 6000
LOAN_SMALL_LIMIT = 100
LOAN_LARGE_LIMIT = 160

# Order used when printing items in a rule.
ITEM_ORDER = [
    "Credit_Good", "Credit_Bad",
    "High_Income", "Medium_Income", "Low_Income",
    "Large_Loan", "Medium_Loan", "Small_Loan",
    "Graduate", "Not_Graduate",
    "Salaried", "Self_Employed",
    "Married", "Unmarried",
    "Dependents_0", "Has_Dependents",
    "Semiurban", "Urban", "Rural",
    "Approved", "Rejected",
]

ITEM_LABELS = {
    "Credit_Good": "Good Credit History",
    "Credit_Bad": "Poor Credit History",
    "High_Income": "High Income (6,000+)",
    "Medium_Income": "Medium Income (3,000-5,999)",
    "Low_Income": "Low Income (<3,000)",
    "Large_Loan": "Large Loan (>160k)",
    "Medium_Loan": "Medium Loan (100-160k)",
    "Small_Loan": "Small Loan (<100k)",
    "Graduate": "Graduate",
    "Not_Graduate": "Not Graduate",
    "Salaried": "Salaried",
    "Self_Employed": "Self-Employed",
    "Married": "Married",
    "Unmarried": "Unmarried",
    "Dependents_0": "No Dependents",
    "Has_Dependents": "Has Dependents",
    "Semiurban": "Semiurban Area",
    "Urban": "Urban Area",
    "Rural": "Rural Area",
    "Approved": "Approved",
    "Rejected": "Rejected",
}


def friendly_item(item):
    """Return a human-readable label for an internal item name."""
    return ITEM_LABELS.get(item, item)


def items_to_text(items):
    """Join a collection of internal items into a readable phrase."""
    order = {item: position for position, item in enumerate(ITEM_ORDER)}

    def sort_key(item):
        return (order.get(item, len(order)), str(item))

    return " + ".join(friendly_item(item) for item in sorted(items, key=sort_key))


# ---------------------------------------------------------------------------
# 2. Turning applicants into transactions (baskets of items)
# ---------------------------------------------------------------------------

def get_income_band(total_income):
    """Convert total monthly income into a simple category item."""
    if total_income < INCOME_LOW_LIMIT:
        return "Low_Income"
    if total_income < INCOME_HIGH_LIMIT:
        return "Medium_Income"
    return "High_Income"


def get_loan_band(loan_amount):
    """Convert LoanAmount (thousands) into a simple category item."""
    if loan_amount < LOAN_SMALL_LIMIT:
        return "Small_Loan"
    if loan_amount <= LOAN_LARGE_LIMIT:
        return "Medium_Loan"
    return "Large_Loan"


def build_applicant_items(applicant):
    """
    Turn one applicant's details into a list of items.

    'applicant' can be a pandas Series, a dictionary, or a one-row DataFrame.
    No outcome item is added here; that is done separately in build_transactions.
    """
    if isinstance(applicant, pd.DataFrame):
        applicant = applicant.iloc[0].to_dict()
    elif isinstance(applicant, pd.Series):
        applicant = applicant.to_dict()

    applicant_income = float(applicant["ApplicantIncome"])
    coapplicant_income = float(applicant["CoapplicantIncome"])
    loan_amount = float(applicant["LoanAmount"])
    credit_history = int(float(applicant["Credit_History"]))

    education = str(applicant["Education"])
    self_employed = str(applicant["Self_Employed"])
    married = str(applicant["Married"])
    dependents = str(applicant["Dependents"])
    property_area = str(applicant["Property_Area"])

    items = [
        get_income_band(applicant_income + coapplicant_income),
        get_loan_band(loan_amount),
        "Credit_Good" if credit_history == 1 else "Credit_Bad",
        "Graduate" if education == "Graduate" else "Not_Graduate",
        "Salaried" if self_employed == "No" else "Self_Employed",
        "Married" if married == "Yes" else "Unmarried",
        "Dependents_0" if dependents == "0" else "Has_Dependents",
        property_area,
    ]
    return items


def build_transactions(filled_features, loan_status):
    """
    Build one transaction per applicant, adding the outcome item
    'Approved' (1) or 'Rejected' (0).
    """
    transactions = []
    for (_, row), status in zip(filled_features.iterrows(), loan_status):
        items = build_applicant_items(row)
        items.append("Approved" if int(status) == 1 else "Rejected")
        transactions.append(items)
    return transactions


# ---------------------------------------------------------------------------
# 3. FP-Growth and association rules
# ---------------------------------------------------------------------------

def mine_association_rules(
    transactions,
    min_support=MIN_SUPPORT,
    min_confidence=MIN_CONFIDENCE,
    max_antecedent_items=MAX_ANTECEDENT_ITEMS,
):
    """
    Run FP-Growth on transactions and return useful outcome rules.

    Returns a dictionary with:
      - frequent_itemsets: all itemsets found by FP-Growth
      - rules: readable rules whose consequent is Approved or Rejected
      - counts and thresholds for display
    """
    encoder = TransactionEncoder()
    one_hot_array = encoder.fit(transactions).transform(transactions)
    one_hot_df = pd.DataFrame(one_hot_array, columns=encoder.columns_)

    frequent_itemsets = fpgrowth(
        one_hot_df,
        min_support=min_support,
        use_colnames=True,
    )

    all_rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=min_confidence,
    )

    # Keep only positive associations (lift > 1).
    all_rules = all_rules[all_rules["lift"] > 1.0].copy()

    # Antecedents must describe applicant characteristics, not the outcome.
    all_rules = all_rules[
        all_rules["antecedents"].apply(lambda items: set(items).isdisjoint(OUTCOME_ITEMS))
    ].copy()

    # Keep rules that predict ONE outcome: Approved or Rejected.
    outcome_rules = all_rules[
        all_rules["consequents"].apply(
            lambda items: len(items) == 1 and next(iter(items)) in OUTCOME_ITEMS
        )
    ].copy()

    outcome_rules["consequent"] = outcome_rules["consequents"].apply(lambda items: next(iter(items)))
    outcome_rules["antecedent_size"] = outcome_rules["antecedents"].apply(len)
    outcome_rules["antecedent_text"] = outcome_rules["antecedents"].apply(items_to_text)
    outcome_rules["consequent_text"] = outcome_rules["consequent"].apply(friendly_item)
    outcome_rules["rule_text"] = (
        outcome_rules["antecedent_text"] + " -> " + outcome_rules["consequent_text"]
    )

    # Short rules (up to 3 conditions) are easier for a human to interpret.
    concise_rules = outcome_rules[
        outcome_rules["antecedent_size"] <= max_antecedent_items
    ].copy()
    concise_rules = concise_rules.sort_values(
        by=["lift", "confidence", "support"],
        ascending=False,
    ).reset_index(drop=True)

    return {
        "transactions": transactions,
        "transaction_count": len(transactions),
        "item_count": len(encoder.columns_),
        "encoder_columns": list(encoder.columns_),
        "frequent_itemsets": frequent_itemsets,
        "frequent_count": int(len(frequent_itemsets)),
        "rules_after_lift_count": int(len(all_rules)),
        "outcome_rule_count": int(len(outcome_rules)),
        "rules": concise_rules,
        "min_support": min_support,
        "min_confidence": min_confidence,
        "max_antecedent_items": max_antecedent_items,
    }


def prepare_training_transactions():
    """Split data, fill missing values using train statistics, build baskets."""
    data = clean_data(load_data())
    X_train, X_test, y_train, _ = split_data(data)
    X_train_filled, _, _ = fill_missing_values(X_train, X_test)
    transactions = build_transactions(X_train_filled, y_train)
    return transactions


def mine_rules_from_training_data():
    """Convenience function used by the app and by model_comparison.py."""
    transactions = prepare_training_transactions()
    return mine_association_rules(transactions)


# ---------------------------------------------------------------------------
# 4. Selecting and matching rules for display
# ---------------------------------------------------------------------------

def get_top_rules(rules_df, n_per_outcome=6):
    """
    Return the top N Approved rules and top N Rejected rules.
    Rules are ranked by lift, then confidence, then support.
    """
    if rules_df.empty:
        return rules_df.copy()

    parts = []
    for outcome in ["Approved", "Rejected"]:
        subset = rules_df[rules_df["consequent"] == outcome].copy()
        subset = subset.sort_values(
            by=["lift", "confidence", "support"], ascending=False
        ).head(n_per_outcome)
        parts.append(subset)

    top = pd.concat(parts, ignore_index=True)
    return top


def get_relevant_rules(applicant_items, rules_df, top_n=6):
    """
    Find rules whose antecedent is completely contained in the applicant's
    item basket.  More specific rules (more conditions) are shown first.
    """
    applicant_set = set(applicant_items)

    if rules_df.empty:
        return rules_df.copy()

    matched_mask = rules_df["antecedents"].apply(
        lambda antecedent: set(antecedent).issubset(applicant_set)
    )
    matched = rules_df[matched_mask].copy()
    matched = matched.sort_values(
        by=["antecedent_size", "confidence", "lift", "support"],
        ascending=False,
    ).head(top_n)
    return matched.reset_index(drop=True)


def build_recommendations(rules_df, max_per_outcome=3):
    """
    Convert the strongest patterns into plain-language observations.

    These are associations seen in historical training data, NOT proof that
    an applicant characteristic causes approval or rejection.
    """
    recommendations = []
    for outcome in ["Approved", "Rejected"]:
        subset = rules_df[rules_df["consequent"] == outcome].copy()
        subset = subset.sort_values(
            by=["lift", "confidence", "support"], ascending=False
        ).head(max_per_outcome)

        for _, rule in subset.iterrows():
            text = (
                f"If {rule['antecedent_text']}, the application was "
                f"{outcome.lower()} in {rule['confidence']:.1%} of matching "
                f"training cases (support {rule['support']:.1%}, lift {rule['lift']:.2f})."
            )
            recommendations.append(
                {
                    "outcome": outcome,
                    "rule_text": rule["rule_text"],
                    "text": text,
                    "confidence": float(rule["confidence"]),
                    "support": float(rule["support"]),
                    "lift": float(rule["lift"]),
                }
            )
    return recommendations


# ---------------------------------------------------------------------------
# 5. Run this file directly to see FP-Growth patterns
# ---------------------------------------------------------------------------

def main():
    print("=" * 74)
    print("ALGORITHM 3: FP-GROWTH ASSOCIATION-RULE MINING")
    print("=" * 74)

    result = mine_rules_from_training_data()
    n = result["transaction_count"]
    rules = result["rules"]

    print(f"Training transactions mined : {n}")
    print(f"Distinct items              : {result['item_count']}")
    print(f"Minimum support             : {result['min_support']:.0%}")
    print(f"Minimum confidence          : {result['min_confidence']:.0%}")
    print(f"Frequent itemsets found     : {result['frequent_count']}")
    print(f"Outcome rules (all lengths) : {result['outcome_rule_count']}")
    print(f"Concise outcome rules (<= {result['max_antecedent_items']} conditions): {len(rules)}")

    top_rules = get_top_rules(rules, n_per_outcome=5)
    print("\nTop rules (strongest Approved patterns + strongest Rejected patterns):")
    for _, rule in top_rules.iterrows():
        count = int(round(rule["support"] * n))
        print(
            f"  {rule['rule_text']}\n"
            f"      support = {rule['support']:.3f} ({count}/{n}), "
            f"confidence = {rule['confidence']:.3f}, lift = {rule['lift']:.2f}"
        )

    print("\nPlain-language observations from these rules:")
    for item in build_recommendations(rules, max_per_outcome=2):
        print("  -", item["text"])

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
    sample_items = build_applicant_items(sample)
    matched = get_relevant_rules(sample_items, rules, top_n=5)

    print("\nSample applicant basket:")
    print("  " + ", ".join(friendly_item(item) for item in sample_items))
    print("\nRelevant FP-Growth patterns for the sample applicant:")
    if matched.empty:
        print("  No exact rule matched.")
    else:
        for _, rule in matched.iterrows():
            print(
                f"  {rule['rule_text']} "
                f"(confidence {rule['confidence']:.1%}, lift {rule['lift']:.2f})"
            )

    print("\nRemember: association rules describe patterns, not causation.")
    print("They are NOT used to calculate classification accuracy.")


if __name__ == "__main__":
    main()
