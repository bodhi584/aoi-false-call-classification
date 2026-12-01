"""Simple threshold trade-off experiment for Issue #48 (recall vs. specificity)."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier

# Reuse load and split from replicate_pfab2025.py for consistent data loading and splits
from scripts.replicate_pfab2025 import load, split

TARGET_RECALL = 0.99       # Target: recall >= 99% (slip <= 1%)
TARGET_SPECIFICITY = 0.40  # Target: specificity >= 40% (false calls released)


def evaluate_thresholds(X_train, y_train, X_eval, y_eval, thresholds, seed=42):
    """Train a simple model and compute recall and specificity for each threshold."""
    # Fit a straightforward balanced random forest classifier on the training set
    clf = BalancedRandomForestClassifier(
        n_estimators=100,
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    # Get predicted probability of class 1 (true defect) for each evaluation joint
    probs = clf.predict_proba(X_eval)[:, 1]

    rows = []
    for t in thresholds:
        # Joints with probability below threshold t are released as false calls (class 0)
        released = probs < t

        # Recall: share of true defects (y == 1) that are not released
        true_defects = y_eval == 1
        recall = float((~released[true_defects]).mean())

        # Specificity: share of false calls (y == 0) that are released
        false_calls = y_eval == 0
        specificity = float(released[false_calls].mean())

        rows.append({
            "threshold": float(t),
            "recall": recall,
            "slip": 1.0 - recall,
            "specificity": specificity,
        })

    return pd.DataFrame(rows)


def plot_tradeoff(df, out_path):
    """Save a simple chart of specificity vs. recall with target reference lines."""
    fig, ax = plt.subplots(figsize=(7, 4.5))

    # Plot recall on the x-axis and specificity on the y-axis
    ax.plot(df["recall"] * 100, df["specificity"] * 100, marker="o", linewidth=2)

    # Mark minimum required recall (99%) and target specificity (40%)
    ax.axvline(TARGET_RECALL * 100, color="red", linestyle="--", label="Min Recall (99%)")
    ax.axhline(TARGET_SPECIFICITY * 100, color="green", linestyle="--", label="Target Specificity (40%)")

    ax.set_xlabel("Recall (%) — True Defects Caught")
    ax.set_ylabel("Specificity (%) — False Calls Released")
    ax.set_title("Recall vs. Specificity Trade-Off")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(data_path="data/dataset.csv"):
    """Load dataset, sweep thresholds, and save CSV results and trade-off chart."""
    # Load X and y in chronological order
    X, y = load(data_path)

    # Split data using the repository's split helper
    X_hp, y_hp, _, _, slices = split(X, y, seed=42)

    # Combine later slices into one evaluation set for a simple first pass
    X_later = np.vstack([s[0] for s in slices])
    y_later = np.concatenate([s[1] for s in slices])

    # Evaluate thresholds from 0.05 to 0.95
    thresholds = np.round(np.linspace(0.05, 0.95, 19), 2)
    df = evaluate_thresholds(X_hp, y_hp, X_later, y_later, thresholds, seed=42)

    # Save CSV and PNG outputs
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/tradeoff_recall_specificity.csv", index=False)
    plot_tradeoff(df, Path("docs/img/recall_specificity_tradeoff.png"))

    print("Done! Generated files:")
    print("- results/tradeoff_recall_specificity.csv")
    print("- docs/img/recall_specificity_tradeoff.png")


if __name__ == "__main__":
    main(*sys.argv[1:])