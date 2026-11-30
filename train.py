"""FUTURE_ML_02 - Support Ticket Classification & Priority Tagging

Trains (1) a ticket CATEGORY classifier and (2) a PRIORITY classifier, compares
several models with cross-validation, evaluates on a held-out test set, and
saves the best models + charts.

    python generate_data.py          # only if you have no real dataset
    python train.py
    python train.py --data tickets.csv --text-col Description --category-col Type --priority-col Priority
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from text_utils import clean_text, rule_priority

OUT, MODELS = Path("outputs"), Path("models")
OUT.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130})


def build(clf):
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                     ("clf", clf)])


CANDIDATES = {
    "Naive Bayes": MultinomialNB(alpha=0.3),
    "Logistic Regression": LogisticRegression(max_iter=2000, C=5, class_weight="balanced"),
    "Linear SVM": LinearSVC(C=1.0, class_weight="balanced"),
}


def select_and_fit(X_tr, y_tr, label):
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    scores = {n: float(cross_val_score(build(m), X_tr, y_tr, cv=cv, scoring="f1_macro").mean())
              for n, m in CANDIDATES.items()}
    print(f"\n[{label}] 5-fold CV macro-F1:", {k: round(v, 3) for k, v in scores.items()})
    best = max(scores, key=scores.get)
    print(f"[{label}] best model -> {best}")
    return best, build(CANDIDATES[best]).fit(X_tr, y_tr), scores


def main(a):
    df = pd.read_csv(a.data).rename(columns={a.text_col: "text", a.category_col: "category",
                                             a.priority_col: "priority"})
    df = df.dropna(subset=["text", "category", "priority"]).drop_duplicates()
    df["clean"] = df["text"].map(clean_text)
    df = df[df["clean"].str.len() > 0]
    print(f"{len(df)} tickets | categories: {df.category.nunique()} | priorities: {sorted(df.priority.unique())}")

    # ---------------- Model 1: category
    Xtr, Xte, ytr, yte, idx_tr, idx_te = train_test_split(
        df["clean"], df["category"], df.index, test_size=0.2, stratify=df["category"], random_state=42)
    cat_name, cat_model, cat_cv = select_and_fit(Xtr, ytr, "Category")
    cat_pred = cat_model.predict(Xte)
    cat_report = classification_report(yte, cat_pred, output_dict=True)
    print("\nCATEGORY test report\n", classification_report(yte, cat_pred))

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ConfusionMatrixDisplay.from_predictions(yte, cat_pred, ax=ax, xticks_rotation=40, cmap="Blues", colorbar=False)
    ax.set_title(f"Category confusion matrix ({cat_name})"); fig.tight_layout()
    fig.savefig(OUT / "01_category_confusion_matrix.png"); plt.close(fig)

    # ---------------- Model 2: priority (ML on text + predicted category hint)
    def with_cat(texts, cats):
        return texts + " cat_" + pd.Series(cats, index=texts.index).str.replace(r"\W+", "", regex=True)

    ptr = with_cat(df.loc[idx_tr, "clean"], df.loc[idx_tr, "category"])
    pte = with_cat(df.loc[idx_te, "clean"], cat_pred)           # uses *predicted* category: realistic
    pri_name, pri_model, pri_cv = select_and_fit(ptr, df.loc[idx_tr, "priority"], "Priority")
    pri_pred = pri_model.predict(pte)
    y_pri = df.loc[idx_te, "priority"]

    # Hybrid: ML prediction escalated to High when a critical rule fires
    rule_pred = np.array([rule_priority(t, c) for t, c in zip(df.loc[idx_te, "text"], cat_pred)])
    hybrid = np.where((rule_pred == "High") & (pri_pred != "High"), "High", pri_pred)

    pri_scores = {k: float(v) for k, v in {"Rule-based only": f1_score(y_pri, rule_pred, average="macro"),
                  f"ML ({pri_name})": f1_score(y_pri, pri_pred, average="macro"),
                  "Hybrid (ML + critical rules)": f1_score(y_pri, hybrid, average="macro")}.items()}
    print("\nPRIORITY macro-F1 on test:", {k: round(v, 3) for k, v in pri_scores.items()})
    best_pri = max(pri_scores, key=pri_scores.get)
    final_pri_pred = {"Rule-based only": rule_pred, f"ML ({pri_name})": pri_pred}.get(best_pri, hybrid)
    print(f"Chosen priority strategy: {best_pri}")
    print(classification_report(y_pri, final_pri_pred))

    order = [p for p in ["High", "Medium", "Low"] if p in y_pri.unique()]
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ConfusionMatrixDisplay.from_predictions(y_pri, final_pri_pred, labels=order, ax=ax, cmap="Oranges", colorbar=False)
    ax.set_title(f"Priority confusion matrix\n({best_pri})"); fig.tight_layout()
    fig.savefig(OUT / "02_priority_confusion_matrix.png"); plt.close(fig)

    # ---------------- model comparison + top terms
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    pd.Series(cat_cv).sort_values().plot.barh(ax=axs[0], color="#2563eb"); axs[0].set_title("Category: CV macro-F1")
    pd.Series(pri_scores).sort_values().plot.barh(ax=axs[1], color="#f59e0b"); axs[1].set_title("Priority: test macro-F1")
    for a_ in axs: a_.set_xlim(0, 1.05)
    fig.tight_layout(); fig.savefig(OUT / "03_model_comparison.png"); plt.close(fig)

    clf, vec = cat_model.named_steps["clf"], cat_model.named_steps["tfidf"]
    if hasattr(clf, "coef_"):
        terms = np.array(vec.get_feature_names_out())
        lines = ["# Top terms per category\n"]
        for i, c in enumerate(clf.classes_):
            lines.append(f"- **{c}**: " + ", ".join(terms[np.argsort(clf.coef_[i])[-8:][::-1]]))
        (OUT / "top_terms_per_category.md").write_text("\n".join(lines))

    # ---------------- save artifacts
    joblib.dump(cat_model, MODELS / "category_model.joblib")
    joblib.dump(pri_model, MODELS / "priority_model.joblib")
    metrics = {"category_model": cat_name, "category_accuracy": accuracy_score(yte, cat_pred),
               "category_macro_f1": cat_report["macro avg"]["f1-score"],
               "priority_strategy": best_pri, "use_rule_escalation": best_pri.startswith("Hybrid"), "priority_macro_f1": pri_scores[best_pri],
               "priority_accuracy": accuracy_score(y_pri, final_pri_pred)}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\nSaved models/ and outputs/. Final metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/support_tickets.csv")
    p.add_argument("--text-col", default="ticket_text")
    p.add_argument("--category-col", default="category")
    p.add_argument("--priority-col", default="priority")
    main(p.parse_args())
