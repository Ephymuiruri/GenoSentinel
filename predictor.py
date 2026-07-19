"""
Genome Firewall — Module 02: Predictor
Trains a logistic regression per antibiotic on real BV-BRC gene-presence features,
evaluates honestly using leave-one-out cross-validation (appropriate for small n),
and applies the no-call threshold + evidence tagging from the design doc.

Run locally with: python train_predictor.py
Requires: pandas, scikit-learn  ->  pip install pandas scikit-learn
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import (
    balanced_accuracy_score, f1_score, roc_auc_score,
    average_precision_score, brier_score_loss, recall_score
)

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
INPUT_FILE = "training_table_v2.csv"

# Gene columns actually found in your real data (from the last export)
GENE_FEATURES = ["bla", "blaNDM-1", "blaT-6", "smeA", "has_blaTEM", "has_blaSHV", "has_blaCTXM"]

DRUG_LABELS = {
    "label_ampicillin": "ampicillin",
    "label_ampicillin_sulbactam": "ampicillin/sulbactam",
}

# No-call band — same thresholds as the design doc
NO_CALL_LOW = 0.4
NO_CALL_HIGH = 0.6


def classify(prob_resistant, low=NO_CALL_LOW, high=NO_CALL_HIGH):
    if low <= prob_resistant <= high:
        return "no_call"
    return "likely_resistant" if prob_resistant > high else "likely_susceptible"


def evidence_tag(row, gene_cols):
    """Evidence tagging from the design doc: is there a real detected gene, or nothing?"""
    detected = [g for g in gene_cols if row.get(g, 0) == 1]
    if detected:
        return f"known resistance gene(s) detected: {', '.join(detected)}"
    return "no known resistance gene detected in this dataset"


def evaluate_drug(df, label_col, drug_name, gene_cols):
    print(f"\n{'='*60}")
    print(f"DRUG: {drug_name}")
    print(f"{'='*60}")

    data = df.dropna(subset=[label_col]).copy()
    data["y"] = (data[label_col] == "Resistant").astype(int)

    n_resistant = data["y"].sum()
    n_susceptible = len(data) - n_resistant
    print(f"Usable rows: {len(data)}  (Resistant: {n_resistant}, Susceptible: {n_susceptible})")

    if n_susceptible < 3 or n_resistant < 3:
        print("WARNING: fewer than 3 examples in one class. Any metrics below are unreliable —")
        print("treat this as illustrative only, not a validated result. Report this limitation")
        print("plainly rather than presenting the numbers as meaningful performance.")

    X = data[gene_cols].values
    y = data["y"].values

    # Leave-one-out cross-validation: every row gets predicted once, using a model
    # trained on all the OTHER rows. This avoids the "got lucky/unlucky with one split"
    # problem you'd hit with a single train/test split on this few examples.
    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    loo = LeaveOneOut()

    try:
        probs = cross_val_predict(model, X, y, cv=loo, method="predict_proba")[:, 1]
    except Exception as e:
        print(f"Could not compute cross-validated probabilities: {e}")
        return None

    preds = (probs > 0.5).astype(int)

    print("\n--- Honest evaluation metrics (leave-one-out) ---")
    print(f"Balanced accuracy: {balanced_accuracy_score(y, preds):.2f}")
    print(f"Recall (resistant cases correctly caught):   {recall_score(y, preds, pos_label=1):.2f}")
    print(f"Recall (susceptible cases correctly caught): {recall_score(y, preds, pos_label=0):.2f}")
    print(f"F1 score: {f1_score(y, preds):.2f}")
    try:
        print(f"AUROC: {roc_auc_score(y, probs):.2f}")
        print(f"PR-AUC: {average_precision_score(y, probs):.2f}")
    except ValueError:
        print("AUROC/PR-AUC undefined (need both classes present in y) — skipped.")
    print(f"Brier score (lower = better calibrated): {brier_score_loss(y, probs):.3f}")

    # Pooled AUROC/PR-AUC get dominated by ties when most rows share identical
    # (all-zero) features. Report performance split by gene-presence instead —
    # this reflects what the model can and can't actually see.
    has_gene = (X.sum(axis=1) > 0)
    print("\n--- Performance split by gene detection status ---")
    for label, mask in [("Gene DETECTED", has_gene), ("No gene detected", ~has_gene)]:
        n = mask.sum()
        if n == 0:
            continue
        y_sub = y[mask]
        n_res = y_sub.sum()
        n_sus = n - n_res
        print(f"\n{label}: {n} genomes ({n_res} Resistant, {n_sus} Susceptible)")
        if n_res > 0:
            correct_res = ((probs[mask] > 0.5) & (y_sub == 1)).sum()
            print(f"  Of Resistant cases, correctly flagged as Resistant: {correct_res}/{n_res}")
        if n_sus > 0:
            correct_sus = ((probs[mask] <= 0.5) & (y_sub == 0)).sum()
            print(f"  Of Susceptible cases, correctly flagged as Susceptible: {correct_sus}/{n_sus}")

    # Apply no-call logic + evidence tagging to each row's cross-validated prediction
    data["predicted_prob_resistant"] = probs
    data["verdict"] = data["predicted_prob_resistant"].apply(classify)
    data["evidence"] = data.apply(lambda r: evidence_tag(r, gene_cols), axis=1)
    data["actual_lab_result"] = data[label_col]

    no_call_rate = (data["verdict"] == "no_call").mean()
    print(f"\nNo-call rate: {no_call_rate:.0%} of genomes")

    print("\n--- Sample Decision Report rows ---")
    report_cols = ["Genome ID", "actual_lab_result", "verdict",
                   "predicted_prob_resistant", "evidence"]
    print(data[report_cols].head(10).to_string(index=False))

    return data[["Genome ID"] + report_cols[1:]]


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
df = pd.read_csv(INPUT_FILE, dtype={"Genome ID": str})

# Only use gene columns that actually exist in the file (some may be missing
# depending on which exports you merged)
gene_cols_present = [c for c in GENE_FEATURES if c in df.columns]
print(f"Using gene feature columns: {gene_cols_present}")

results = {}
for label_col, drug_name in DRUG_LABELS.items():
    if label_col in df.columns:
        results[drug_name] = evaluate_drug(df, label_col, drug_name, gene_cols_present)

print("\n\nDone. Reminder: every result above must be confirmed by standard lab testing —")
print("this is a research prototype, not a validated clinical tool.")