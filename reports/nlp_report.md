# Module 3 - Support Ticket Intelligence: Results

Test set = phrasing 5, a wording never seen in training (train = phrasings 0-3, validation = phrasing 4).

## Intent and category (macro-F1, test)

| Model | Intent | Category |
|---|---|---|
| TF-IDF + LR | 0.301 | 0.529 |
| Word2Vec-avg + LR | 0.147 | 0.398 |
| Custom PyTorch net | 0.070 | 0.121 |
| DistilBERT (fine-tuned) | 0.709 | 0.782 |

## Priority and sentiment (macro-F1, test)

| Model | Priority | Sentiment |
|---|---|---|
| TF-IDF + LR | 0.515 | 1.000 |
| Custom PyTorch net | 0.446 | 0.829 |

## Named entities (precision / recall / F1)

| Entity | Method | P | R | F1 |
|---|---|---|---|---|
| dates | regex | 1.000 | 1.000 | 1.000 |
| amounts | regex | 1.000 | 1.000 | 1.000 |
| names | regex | 1.000 | 0.993 | 0.997 |
| names | bert | 1.000 | 1.000 | 1.000 |

## Key findings

- DistilBERT beats the TF-IDF baseline on intent by +0.407 macro-F1 on unseen wording, because pretraining gives it word meaning (e.g. 'credited back' is close to 'refund').
- TF-IDF, Word2Vec (trained on ~1,500 tickets) and the from-scratch PyTorch net only know words seen in training, so they fail on new phrasings.
- Sentiment is easy for TF-IDF because sentiment phrases are shared across all phrasings.
- Best PyTorch optimizer: Adam (checkpoint epoch 19).
- DistilBERT trained in 9.2 min on CPU.

Charts: 12 (Word2Vec), 13 (PyTorch loss), 14 (DistilBERT confusion), 15 (comparison).