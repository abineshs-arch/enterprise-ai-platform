"""Module 3 - fine-tune DistilBERT (HuggingFace Trainer API) on ticket intent.

Train phrasings 0-3, pick best epoch on phrasing 4, test on phrasing 5.
Category is derived from the predicted intent (each intent has one category).
"""
import json
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

from src.nlp.data import CHARTS, MODELS, REPORTS, SEED, label_list, load_splits

MODEL_NAME = "distilbert-base-uncased"
OUT = MODELS / "distilbert"
MAX_LEN, EPOCHS, LR, BATCH = 64, 5, 5e-5, 16


class TicketTextDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.enc = tokenizer(list(texts), truncation=True, max_length=MAX_LEN)
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    pred = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, pred),
            "macro_f1": f1_score(labels, pred, average="macro")}


def main():
    torch.manual_seed(SEED)
    train, val, test = load_splits()
    intents = label_list(train, "intent")
    l2i = {l: i for i, l in enumerate(intents)}
    intent_to_cat = train.groupby("intent")["category"].agg(lambda s: s.mode()[0]).to_dict()

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    ds = {name: TicketTextDataset(df["text"], df["intent"].map(l2i), tok)
          for name, df in [("train", train), ("val", val), ("test", test)]}

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(intents),
        id2label=dict(enumerate(intents)), label2id=l2i)

    args = TrainingArguments(
        output_dir=str(OUT / "checkpoints"),
        eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="macro_f1",
        greater_is_better=True, save_total_limit=1,
        learning_rate=LR, num_train_epochs=EPOCHS, weight_decay=0.01,
        per_device_train_batch_size=BATCH, per_device_eval_batch_size=64,
        logging_steps=20, report_to="none", seed=SEED,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds["train"],
                      eval_dataset=ds["val"], processing_class=tok,
                      data_collator=DataCollatorWithPadding(tok),
                      compute_metrics=compute_metrics)

    start = time.time()
    trainer.train()
    minutes = (time.time() - start) / 60
    print(f"\nTraining took {minutes:.1f} min")

    # ----- TEST on unseen phrasing -----
    logits = trainer.predict(ds["test"]).predictions
    pred_intent = [intents[i] for i in np.argmax(logits, axis=-1)]
    pred_cat = [intent_to_cat[i] for i in pred_intent]
    res = {
        "intent": {"acc": round(accuracy_score(test["intent"], pred_intent), 4),
                   "macro_f1": round(f1_score(test["intent"], pred_intent, average="macro"), 4)},
        "category": {"acc": round(accuracy_score(test["category"], pred_cat), 4),
                     "macro_f1": round(f1_score(test["category"], pred_cat, average="macro"), 4)},
    }
    print("\nDistilBERT TEST (unseen phrasing):")
    for t, r in res.items():
        print(f"  {t:<9} acc={r['acc']:.3f}  macro-F1={r['macro_f1']:.3f}")
    print("\n" + classification_report(test["intent"], pred_intent, zero_division=0))

    base = json.loads((REPORTS / "nlp_baseline_results.json").read_text(encoding="utf-8"))
    print("vs TF-IDF baseline:")
    for t in ["intent", "category"]:
        b = base[t]["test_macro_f1"]
        print(f"  {t:<9} TF-IDF macro-F1={b:.3f} -> DistilBERT {res[t]['macro_f1']:.3f} "
              f"({'BETTER' if res[t]['macro_f1'] > b else 'not better'})")

    # ----- confusion matrix -----
    cm = confusion_matrix(test["intent"], pred_intent, labels=intents)
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(cm, display_labels=intents).plot(ax=ax, xticks_rotation=45,
                                                             colorbar=False)
    ax.set_title("DistilBERT - intent confusion matrix (test = unseen phrasing)")
    fig.tight_layout()
    fig.savefig(CHARTS / "14_distilbert_intent_confusion.png", dpi=120)

    # ----- save final model, remove big checkpoints -----
    trainer.save_model(str(OUT / "final"))
    tok.save_pretrained(str(OUT / "final"))
    shutil.rmtree(OUT / "checkpoints", ignore_errors=True)
    (REPORTS / "distilbert_results.json").write_text(json.dumps({
        "model": MODEL_NAME, "epochs": EPOCHS, "learning_rate": LR,
        "train_minutes": round(minutes, 1), "test": res,
        "intent_to_category": intent_to_cat,
    }, indent=2), encoding="utf-8")
    print("\nSaved models/distilbert/final, reports/distilbert_results.json, charts/14")


if __name__ == "__main__":
    main()