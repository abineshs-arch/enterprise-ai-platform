"""Module 3 - Word2Vec exploration (skip-gram + negative sampling in PyTorch).

gensim does not support Python 3.14 yet, so Word2Vec is written directly
in PyTorch. It learns from ticket text only - no labels are used.
"""
import json
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from src.nlp.data import CHARTS, MODELS, REPORTS, SEED, load_tickets, split

DIM, WINDOW, NEG, EPOCHS, BATCH, MIN_COUNT = 50, 2, 5, 15, 512, 2
PROBE = ["refund", "invoice", "password", "payment", "bug",
         "cancel", "integration", "disappointed"]


def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


def build_vocab(docs):
    counts = Counter(w for d in docs for w in d)
    words = [w for w, c in counts.most_common() if c >= MIN_COUNT]
    return {w: i for i, w in enumerate(words)}, counts


def make_pairs(docs, w2i):
    """(center, context) word pairs inside a +-WINDOW window."""
    centers, contexts = [], []
    for d in docs:
        ids = [w2i[w] for w in d if w in w2i]
        for i, c in enumerate(ids):
            for j in range(max(0, i - WINDOW), min(len(ids), i + WINDOW + 1)):
                if j != i:
                    centers.append(c)
                    contexts.append(ids[j])
    return torch.tensor(centers), torch.tensor(contexts)


class SkipGram(nn.Module):
    def __init__(self, vocab_size, dim):
        super().__init__()
        self.inp = nn.Embedding(vocab_size, dim)   # the word vectors we keep
        self.out = nn.Embedding(vocab_size, dim)   # context vectors
        nn.init.uniform_(self.inp.weight, -0.5 / dim, 0.5 / dim)
        nn.init.zeros_(self.out.weight)

    def forward(self, center, context, negatives):
        c = self.inp(center)                                    # (B, D)
        pos = (c * self.out(context)).sum(-1)                   # (B,)
        neg = torch.bmm(self.out(negatives), c.unsqueeze(-1)).squeeze(-1)  # (B, K)
        return -(F.logsigmoid(pos) + F.logsigmoid(-neg).sum(-1)).mean()


def train(centers, contexts, vocab_size, noise):
    torch.manual_seed(SEED)
    model = SkipGram(vocab_size, DIM)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    n = len(centers)
    for epoch in range(1, EPOCHS + 1):
        perm, total = torch.randperm(n), 0.0
        for s in range(0, n, BATCH):
            idx = perm[s:s + BATCH]
            negs = torch.multinomial(noise, len(idx) * NEG, replacement=True).view(len(idx), NEG)
            loss = model(centers[idx], contexts[idx], negs)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if epoch == 1 or epoch % 5 == 0:
            print(f"  epoch {epoch:>2}  loss {total / n:.4f}")
    return model


def neighbours(emb, w2i, i2w, word, k=5):
    sims = emb @ emb[w2i[word]]
    order = [i for i in np.argsort(-sims) if i2w[i] != word][:k]
    return [(i2w[i], round(float(sims[i]), 2)) for i in order]


def doc_vectors(docs, emb, w2i):
    out = np.zeros((len(docs), emb.shape[1]))
    for n, d in enumerate(docs):
        ids = [w2i[w] for w in d if w in w2i]
        if ids:
            out[n] = emb[ids].mean(0)
    return out


def main():
    df = load_tickets()
    docs = [tokenize(t) for t in df["text"]]
    w2i, counts = build_vocab(docs)
    i2w = {i: w for w, i in w2i.items()}
    centers, contexts = make_pairs(docs, w2i)
    print(f"Vocab {len(w2i)} words | {len(centers)} training pairs")

    freq = torch.tensor([counts[i2w[i]] for i in range(len(w2i))], dtype=torch.float)
    model = train(centers, contexts, len(w2i), freq ** 0.75)

    emb = model.inp.weight.detach().numpy()
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)

    print("\nNearest words (cosine similarity):")
    near = {}
    for w in [p for p in PROBE if p in w2i]:
        near[w] = neighbours(emb, w2i, i2w, w)
        print(f"  {w:<13} " + ", ".join(f"{n}({s})" for n, s in near[w]))

    # Averaged word vectors -> Logistic Regression (same unseen-phrasing test)
    train_df, _, test_df = split(df)
    Xtr = doc_vectors([tokenize(t) for t in train_df["text"]], emb, w2i)
    Xte = doc_vectors([tokenize(t) for t in test_df["text"]], emb, w2i)
    scores = {}
    for task in ["category", "intent"]:
        clf = LogisticRegression(C=10, max_iter=3000, class_weight="balanced")
        pred = clf.fit(Xtr, train_df[task]).predict(Xte)
        scores[task] = {"test_accuracy": round(accuracy_score(test_df[task], pred), 4),
                        "test_macro_f1": round(f1_score(test_df[task], pred, average="macro"), 4)}
        print(f"  Word2Vec-avg + LR  {task:<9} acc={scores[task]['test_accuracy']:.3f} "
              f"macro-F1={scores[task]['test_macro_f1']:.3f}")

    # 2D chart of probe words and their neighbours
    words = sorted({w for w in near} | {n for v in near.values() for n, _ in v[:3]})
    xy = PCA(n_components=2, random_state=SEED).fit_transform(emb[[w2i[w] for w in words]])
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(xy[:, 0], xy[:, 1], s=20)
    for (x, y), w in zip(xy, words):
        ax.annotate(w, (x, y), fontsize=9, color="red" if w in near else "black")
    ax.set_title("Word2Vec (PyTorch skip-gram) - probe words (red) and neighbours, PCA 2D")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    fig.tight_layout()
    fig.savefig(CHARTS / "12_word2vec_pca.png", dpi=120)

    torch.save({"state_dict": model.state_dict(), "vocab": w2i, "dim": DIM},
               MODELS / "word2vec.pt")
    (REPORTS / "word2vec_results.json").write_text(
        json.dumps({"vocab_size": len(w2i), "neighbours": near, "classifier": scores},
                   indent=2), encoding="utf-8")
    print("\nSaved models/word2vec.pt, reports/word2vec_results.json, charts/12_word2vec_pca.png")


if __name__ == "__main__":
    main()