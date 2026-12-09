"""Module 3 - TF-IDF + Logistic Regression baseline for all 4 ticket tasks.

Train on phrasings 0-3, pick C on phrasing 4 (validation),
report on phrasing 5 (test = wordings never seen in training).
"""
import json

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

from src.nlp.data import MODELS, REPORTS, TASKS, load_splits, task_data

C_GRID = [0.1, 1, 10, 100]


def make_model(C):
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2),
                                  min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(C=C, max_iter=3000, class_weight="balanced")),
    ])


def top_words(model, n=6):
    """Highest-weight words for each class - what the model relies on."""
    vocab = np.array(model.named_steps["tfidf"].get_feature_names_out())
    clf = model.named_steps["clf"]
    out = {}
    for i, cls in enumerate(clf.classes_):
        idx = np.argsort(clf.coef_[i])[::-1][:n]
        out[cls] = vocab[idx].tolist()
    return out


def run_task(task, train, val, test):
    tr, va, te = task_data(train, task), task_data(val, task), task_data(test, task)

    best_C, best_f1 = None, -1
    for C in C_GRID:
        m = make_model(C).fit(tr["text"], tr[task])
        f1 = f1_score(va[task], m.predict(va["text"]), average="macro")
        print(f"  C={C:<6} val macro-F1 = {f1:.3f}")
        if f1 > best_f1:
            best_C, best_f1 = C, f1

    model = make_model(best_C).fit(tr["text"], tr[task])
    pred = model.predict(te["text"])
    result = {
        "best_C": best_C,
        "val_macro_f1": round(best_f1, 4),
        "test_accuracy": round(accuracy_score(te[task], pred), 4),
        "test_macro_f1": round(f1_score(te[task], pred, average="macro"), 4),
    }
    print(f"  -> best C={best_C} | TEST acc={result['test_accuracy']:.3f} "
          f"macro-F1={result['test_macro_f1']:.3f}")
    return model, result, pred, te


def main():
    MODELS.mkdir(exist_ok=True)
    train, val, test = load_splits()
    models, results = {}, {}

    for task in TASKS:
        print(f"\n=== {task} ===")
        model, result, pred, te = run_task(task, train, val, test)
        models[task], results[task] = model, result
        if task == "intent":
            print("\nIntent - test classification report:")
            print(classification_report(te[task], pred, zero_division=0))
            print("Top words per intent:")
            for cls, words in top_words(model).items():
                print(f"  {cls:<20} {', '.join(words)}")

    joblib.dump(models, MODELS / "tfidf_baseline.joblib")
    (REPORTS / "nlp_baseline_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")

    print("\nSummary (TEST = unseen phrasing):")
    for task, r in results.items():
        print(f"  {task:<10} acc={r['test_accuracy']:.3f}  macro-F1={r['test_macro_f1']:.3f}")
    print("\nSaved models/tfidf_baseline.joblib and reports/nlp_baseline_results.json")


if __name__ == "__main__":
    main()