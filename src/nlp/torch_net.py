"""Module 3 - custom PyTorch text classifier (multi-task, 4 heads).

Dataset + DataLoader, own train/eval loops, 3 optimizers compared
(SGD, Adam, AdamW); best checkpoint saved by validation macro-F1.
"""
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

from src.nlp.data import CHARTS, MODELS, REPORTS, SEED, TASKS, label_list, load_splits
from src.nlp.word2vec import tokenize

MAX_LEN, EMB, HIDDEN, EPOCHS, BATCH = 48, 64, 128, 20, 32
PAD, UNK = 0, 1
LOSS = nn.CrossEntropyLoss(ignore_index=-100)   # -100 = missing label (priority)
OPTIMIZERS = {
    "SGD": lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9),
    "Adam": lambda p: torch.optim.Adam(p, lr=1e-3),
    "AdamW": lambda p: torch.optim.AdamW(p, lr=1e-3, weight_decay=0.01),
}


def build_vocab(texts, min_count=2):
    counts = Counter(w for t in texts for w in tokenize(t))
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for w, c in counts.most_common():
        if c >= min_count:
            vocab[w] = len(vocab)
    return vocab


def encode(text, vocab):
    ids = [vocab.get(w, UNK) for w in tokenize(text)][:MAX_LEN]
    return ids + [PAD] * (MAX_LEN - len(ids))


class TicketDataset(Dataset):
    def __init__(self, df, vocab, labels):
        self.x = torch.tensor([encode(t, vocab) for t in df["text"]])
        self.y = {}
        for task in TASKS:
            idx = {c: i for i, c in enumerate(labels[task])}
            self.y[task] = torch.tensor([idx.get(v, -100) for v in df[task]])

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], {t: self.y[t][i] for t in TASKS}


class TicketNet(nn.Module):
    def __init__(self, vocab_size, n_classes):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, EMB, padding_idx=PAD)
        self.body = nn.Sequential(nn.Linear(EMB * 2, HIDDEN), nn.ReLU(), nn.Dropout(0.3))
        self.heads = nn.ModuleDict({t: nn.Linear(HIDDEN, n) for t, n in n_classes.items()})

    def forward(self, x):
        mask = (x != PAD).unsqueeze(-1).float()
        e = self.emb(x)
        mean = (e * mask).sum(1) / mask.sum(1).clamp(min=1)
        mx = (e + (mask - 1) * 1e9).max(1).values
        mx = torch.where(mask.sum(1) > 0, mx, torch.zeros_like(mx))
        h = self.body(torch.cat([mean, mx], -1))
        return {t: head(h) for t, head in self.heads.items()}


def run_epoch(model, loader, opt=None):
    training = opt is not None
    model.train(training)
    total, n = 0.0, 0
    preds, trues = {t: [] for t in TASKS}, {t: [] for t in TASKS}
    with torch.set_grad_enabled(training):
        for x, y in loader:
            out = model(x)
            loss = sum(LOSS(out[t], y[t]) for t in TASKS)
            if training:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += loss.item() * len(x)
            n += len(x)
            for t in TASKS:
                preds[t] += out[t].argmax(1).tolist()
                trues[t] += y[t].tolist()
    return total / n, preds, trues


def metrics(preds, trues):
    res = {}
    for t in TASKS:
        p, y = np.array(preds[t]), np.array(trues[t])
        m = y != -100
        res[t] = {"acc": round(accuracy_score(y[m], p[m]), 4),
                  "macro_f1": round(f1_score(y[m], p[m], average="macro"), 4)}
    res["avg_macro_f1"] = round(float(np.mean([res[t]["macro_f1"] for t in TASKS])), 4)
    return res


def train_one(name, make_opt, loaders, vocab, labels):
    torch.manual_seed(SEED)
    model = TicketNet(len(vocab), {t: len(labels[t]) for t in TASKS})
    opt = make_opt(model.parameters())
    path = MODELS / f"textnet_{name.lower()}.pt"
    best, hist = -1.0, {"train": [], "val": []}
    for ep in range(1, EPOCHS + 1):
        tl, _, _ = run_epoch(model, loaders["train"], opt)
        vl, p, y = run_epoch(model, loaders["val"])
        f1 = metrics(p, y)["avg_macro_f1"]
        hist["train"].append(tl)
        hist["val"].append(vl)
        if f1 > best:
            best = f1
            torch.save({"epoch": ep, "model_state": model.state_dict(),
                        "optimizer_state": opt.state_dict(), "val_avg_macro_f1": f1,
                        "vocab": vocab, "labels": labels,
                        "config": {"emb": EMB, "hidden": HIDDEN, "max_len": MAX_LEN}}, path)
    print(f"  {name:<6} best val avg macro-F1 = {best:.3f}")
    return best, hist, path


def main():
    train, val, test = load_splits()
    vocab = build_vocab(train["text"])               # vocab from TRAIN only
    labels = {t: label_list(train, t) for t in TASKS}
    g = torch.Generator().manual_seed(SEED)
    loaders = {
        "train": DataLoader(TicketDataset(train, vocab, labels), BATCH, shuffle=True, generator=g),
        "val": DataLoader(TicketDataset(val, vocab, labels), BATCH),
        "test": DataLoader(TicketDataset(test, vocab, labels), BATCH),
    }
    print(f"Vocab {len(vocab)} | train batches {len(loaders['train'])}")

    runs = {name: train_one(name, mk, loaders, vocab, labels) for name, mk in OPTIMIZERS.items()}
    best_name = max(runs, key=lambda k: runs[k][0])

    ckpt = torch.load(runs[best_name][2], weights_only=False)
    model = TicketNet(len(vocab), {t: len(labels[t]) for t in TASKS})
    model.load_state_dict(ckpt["model_state"])
    _, p, y = run_epoch(model, loaders["test"])
    test_res = metrics(p, y)

    print(f"\nBest optimizer: {best_name} (checkpoint epoch {ckpt['epoch']})")
    print("TEST (unseen phrasing):")
    for t in TASKS:
        print(f"  {t:<10} acc={test_res[t]['acc']:.3f}  macro-F1={test_res[t]['macro_f1']:.3f}")

    fig, ax = plt.subplots(figsize=(9, 5))
    for name, (_, hist, _) in runs.items():
        ax.plot(hist["train"], label=f"{name} train")
        ax.plot(hist["val"], "--", label=f"{name} val")
    ax.set_title("Custom PyTorch net - loss per epoch by optimizer")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Sum of 4 task losses")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS / "13_textnet_loss_curves.png", dpi=120)

    (REPORTS / "textnet_results.json").write_text(json.dumps({
        "val_avg_macro_f1": {k: v[0] for k, v in runs.items()},
        "best_optimizer": best_name, "best_epoch": ckpt["epoch"], "test": test_res,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved models/textnet_*.pt, reports/textnet_results.json, charts/13")


if __name__ == "__main__":
    main()