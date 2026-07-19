"""
Genome Firewall — Module 02b: Predictor at scale (n=1,556, not n=47)

Compares two models on the same expanded, real BV-BRC data:
  1. L1-regularized logistic regression — same interpretable shape as the
     original predictor.py, but L1 automatically zeroes out irrelevant genes
     instead of us hand-picking a frequency cutoff. Keeps per-gene
     coefficients, which is what evidence_tag() and explain.py's grounded
     explanations depend on.
  2. Random Forest — can capture gene-gene interactions (e.g. "resistant
     only if gene A AND gene B are both present") that logistic regression
     can't. Reported as a comparison/sanity-check, not a replacement — its
     feature_importances_ are not the same thing as "this gene caused this
     verdict", so it does not feed the evidence-tagging/explanation layer.

Why raw gene columns are filtered first: of 1,247 distinct genes found
across both fetches, ~500 appear in >98% or <2% of all 1,556 genomes —
these are core housekeeping genes (gyrB, rpoB, murA, emrB...) that BV-BRC
tags under "Antibiotic Resistance" because they're drug targets or
intrinsic efflux/regulatory machinery, not acquired resistance genes.
Nearly every E. coli has them, resistant or susceptible alike, so they
carry ~zero information for this task and would just add noise/overfitting
risk. We keep only genes present in 2%-90% of genomes — a low bar, wide
enough to let L1 do the real feature selection rather than us guessing.
"""

import csv
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    balanced_accuracy_score, f1_score, roc_auc_score,
    average_precision_score, brier_score_loss, recall_score
)

INPUT_FILE = "data/training_table_with_all_genes.csv"
MIN_FREQ_FRAC = 0.02   # drop genes in fewer than 2% of genomes (likely noise/rare hits)
MAX_FREQ_FRAC = 0.90   # drop genes in more than 90% of genomes (near-universal, uninformative)

NO_CALL_LOW, NO_CALL_HIGH = 0.4, 0.6
N_FOLDS = 5  # n=1,556 is large enough for k-fold; LOOCV (used at n=47) would be needlessly slow here


def load_data():
    rows = []
    with open(INPUT_FILE) as f:
        reader = csv.DictReader(f)
        gene_cols = [c for c in reader.fieldnames if c.startswith("has_")]
        label_cols = [c for c in reader.fieldnames if c.startswith("label_")]
        for row in reader:
            rows.append(row)
    return rows, gene_cols, label_cols


def filter_gene_columns(rows, gene_cols):
    """Keep only genes with variable presence across the cohort — the ones
    that can actually distinguish Resistant from Susceptible genomes."""
    n = len(rows)
    freq = {c: sum(1 for r in rows if r[c] == "1") for c in gene_cols}
    keep = [c for c in gene_cols
            if MIN_FREQ_FRAC * n <= freq[c] <= MAX_FREQ_FRAC * n]
    print(f"Gene columns: {len(gene_cols)} total -> {len(keep)} kept "
          f"after dropping near-universal/near-absent genes")
    return keep


def build_xy(rows, gene_cols, label_col):
    data = [r for r in rows if r[label_col] in ("Resistant", "Susceptible")]
    X = np.array([[int(r[c]) for c in gene_cols] for r in data])
    y = np.array([1 if r[label_col] == "Resistant" else 0 for r in data])
    return X, y, data


def classify(prob, low=NO_CALL_LOW, high=NO_CALL_HIGH):
    if low <= prob <= high:
        return "no_call"
    return "likely_resistant" if prob > high else "likely_susceptible"


def evaluate_model(model_name, model, X, y):
    print(f"\n--- {model_name} ---")
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=0)
    # random_state=0 fixed for reproducibility — NOT tuned/cherry-picked
    probs = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    preds = (probs > 0.5).astype(int)

    balanced_acc = balanced_accuracy_score(y, preds)
    auroc = roc_auc_score(y, probs)
    brier = brier_score_loss(y, probs)

    print(f"Balanced accuracy: {balanced_acc:.3f}")
    print(f"Recall (Resistant): {recall_score(y, preds, pos_label=1):.3f}")
    print(f"Recall (Susceptible): {recall_score(y, preds, pos_label=0):.3f}")
    print(f"F1: {f1_score(y, preds):.3f}")
    print(f"AUROC: {auroc:.3f}")
    print(f"PR-AUC: {average_precision_score(y, probs):.3f}")
    print(f"Brier score: {brier:.3f}")

    verdicts = [classify(p) for p in probs]
    no_call_rate = verdicts.count("no_call") / len(verdicts)
    print(f"No-call rate: {no_call_rate:.0%}")

    # Gene-presence-conditioned breakdown — same honesty check as predictor.py
    has_any_gene = X.sum(axis=1) > 0
    for label, mask in [("Has >=1 kept gene", has_any_gene), ("No kept gene detected", ~has_any_gene)]:
        n = mask.sum()
        if n == 0:
            continue
        y_sub, p_sub = y[mask], probs[mask]
        n_res, n_sus = y_sub.sum(), n - y_sub.sum()
        print(f"  {label}: {n} genomes ({n_res} R, {n_sus} S)", end="")
        if n_res > 0:
            correct_res = ((p_sub > 0.5) & (y_sub == 1)).sum()
            print(f" | R correctly flagged: {correct_res}/{n_res}", end="")
        if n_sus > 0:
            correct_sus = ((p_sub <= 0.5) & (y_sub == 0)).sum()
            print(f" | S correctly flagged: {correct_sus}/{n_sus}", end="")
        print()

    summary = {
        "balanced_accuracy": balanced_acc,
        "auroc": auroc,
        "brier": brier,
        "no_call_rate": no_call_rate,
    }
    return probs, summary


def top_l1_coefficients(model, X, y, gene_cols, top_n=15):
    """Fit on all data (not CV) just to inspect which genes L1 kept —
    for the evidence-tagging story, not for evaluation numbers."""
    model.fit(X, y)
    coefs = model.coef_[0]
    ranked = sorted(zip(gene_cols, coefs), key=lambda x: -abs(x[1]))
    print(f"\nTop {top_n} genes by L1 coefficient magnitude (fit on all data, for inspection only):")
    for gene, coef in ranked[:top_n]:
        direction = "-> Resistant" if coef > 0 else "-> Susceptible"
        gene_name = gene[4:]  # strip "has_" prefix
        print(f"  {coef:+.3f}  {gene_name:30s} {direction}")


def run_drug(label_col, drug_name, rows, gene_cols):
    print(f"\n{'='*70}\nDRUG: {drug_name}\n{'='*70}")
    X, y, data = build_xy(rows, gene_cols, label_col)
    n_res, n_sus = y.sum(), len(y) - y.sum()
    print(f"n={len(y)}  ({n_res} Resistant, {n_sus} Susceptible)")

    if n_sus < 5 or n_res < 5:
        print("WARNING: fewer than 5 in one class — treat results as illustrative only.")
        return None

    l1_model = LogisticRegression(penalty="l1", solver="liblinear",
                                    class_weight="balanced", C=0.1, max_iter=1000)
    _, l1_summary = evaluate_model("L1-regularized Logistic Regression", l1_model, X, y)
    top_l1_coefficients(LogisticRegression(penalty="l1", solver="liblinear",
                                             class_weight="balanced", C=0.1, max_iter=1000),
                         X, y, gene_cols)

    rf_model = RandomForestClassifier(n_estimators=300, max_depth=6,
                                        class_weight="balanced", random_state=0)
    evaluate_model("Random Forest (comparison only, not used for evidence tagging)", rf_model, X, y)

    return {
        "drug_name": drug_name,
        "n": len(y),
        "n_resistant": int(n_res),
        "n_susceptible": int(n_sus),
        **l1_summary,
    }


def print_ranked_summary(summaries):
    """Sorted, at-a-glance table of every trained drug's L1 model performance,
    highest balanced accuracy first — this is what feeds the decision of
    which drugs are good enough to add to app.py's DRUG_LABELS."""
    if not summaries:
        print("\nNo drug had enough data to train a model.")
        return

    ranked = sorted(summaries, key=lambda s: -s["balanced_accuracy"])
    print(f"\n\n{'='*90}")
    print("RANKED SUMMARY — highest balanced accuracy first (L1 logistic regression)")
    print(f"{'='*90}")
    header = f"{'Drug':30s} {'n':>6s} {'R':>5s} {'S':>5s} {'BalAcc':>8s} {'AUROC':>8s} {'Brier':>8s} {'NoCall':>8s}"
    print(header)
    print("-" * len(header))
    for s in ranked:
        print(f"{s['drug_name']:30s} {s['n']:>6d} {s['n_resistant']:>5d} {s['n_susceptible']:>5d} "
              f"{s['balanced_accuracy']:>8.3f} {s['auroc']:>8.3f} {s['brier']:>8.3f} "
              f"{s['no_call_rate']:>7.0%}")


def main():
    rows, gene_cols, label_cols = load_data()
    gene_cols = filter_gene_columns(rows, gene_cols)

    summaries = []
    for label_col in sorted(label_cols):
        drug_name = label_col[len("label_"):]
        summary = run_drug(label_col, drug_name, rows, gene_cols)
        if summary is not None:
            summaries.append(summary)

    print_ranked_summary(summaries)

    print("\n\nReminder: every result above must be confirmed by standard lab testing —")
    print("this is a research prototype, not a validated clinical tool.")


if __name__ == "__main__":
    main()
