"""Module 3 - compare all ticket models on the unseen-phrasing test.

Reads the saved JSON results and writes reports/nlp_report.md + chart 15.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.nlp.data import CHARTS, REPORTS


def load(name):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def main():
    base = load("nlp_baseline_results.json")
    w2v = load("word2vec_results.json")
    net = load("textnet_results.json")
    bert = load("distilbert_results.json")
    ner = load("ner_results.json")

    tasks = ["intent", "category"]
    rows = {
        "TF-IDF + LR": {t: base[t]["test_macro_f1"] for t in tasks},
        "Word2Vec-avg + LR": {t: w2v["classifier"][t]["test_macro_f1"] for t in tasks},
        "Custom PyTorch net": {t: net["test"][t]["macro_f1"] for t in tasks},
        "DistilBERT (fine-tuned)": {t: bert["test"][t]["macro_f1"] for t in tasks},
    }

    # ----- chart 15 -----
    names = list(rows)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 5))
    for k, t in enumerate(tasks):
        vals = [rows[n][t] for n in names]
        bars = ax.bar(x + (k - 0.5) * 0.38, vals, 0.38, label=t)
        ax.bar_label(bars, fmt="%.2f", fontsize=9)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Macro-F1 on test (unseen phrasing)")
    ax.set_title("Ticket classification - model comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS / "15_nlp_model_comparison.png", dpi=120)

    # ----- markdown report -----
    md = ["# Module 3 - Support Ticket Intelligence: Results", "",
          "Test set = phrasing 5, a wording never seen in training "
          "(train = phrasings 0-3, validation = phrasing 4).", "",
          "## Intent and category (macro-F1, test)", "",
          "| Model | Intent | Category |", "|---|---|---|"]
    for n, r in rows.items():
        md.append(f"| {n} | {r['intent']:.3f} | {r['category']:.3f} |")

    md += ["", "## Priority and sentiment (macro-F1, test)", "",
           "| Model | Priority | Sentiment |", "|---|---|---|",
           f"| TF-IDF + LR | {base['priority']['test_macro_f1']:.3f} | "
           f"{base['sentiment']['test_macro_f1']:.3f} |",
           f"| Custom PyTorch net | {net['test']['priority']['macro_f1']:.3f} | "
           f"{net['test']['sentiment']['macro_f1']:.3f} |"]

    md += ["", "## Named entities (precision / recall / F1)", "",
           "| Entity | Method | P | R | F1 |", "|---|---|---|---|---|"]
    for key, r in ner.items():
        kind, method = key.split("_")
        md.append(f"| {kind} | {method} | {r['precision']:.3f} | "
                  f"{r['recall']:.3f} | {r['f1']:.3f} |")

    gain = rows["DistilBERT (fine-tuned)"]["intent"] - rows["TF-IDF + LR"]["intent"]
    md += ["", "## Key findings", "",
           f"- DistilBERT beats the TF-IDF baseline on intent by {gain:+.3f} macro-F1 "
           "on unseen wording, because pretraining gives it word meaning "
           "(e.g. 'credited back' is close to 'refund').",
           "- TF-IDF, Word2Vec (trained on ~1,500 tickets) and the from-scratch PyTorch "
           "net only know words seen in training, so they fail on new phrasings.",
           "- Sentiment is easy for TF-IDF because sentiment phrases are shared "
           "across all phrasings.",
           f"- Best PyTorch optimizer: {net['best_optimizer']} "
           f"(checkpoint epoch {net['best_epoch']}).",
           f"- DistilBERT trained in {bert['train_minutes']} min on CPU.",
           "", "Charts: 12 (Word2Vec), 13 (PyTorch loss), 14 (DistilBERT confusion), "
           "15 (comparison)."]

    (REPORTS / "nlp_report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print("\nSaved reports/nlp_report.md and charts/15_nlp_model_comparison.png")


if __name__ == "__main__":
    main()