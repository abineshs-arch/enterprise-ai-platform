# Transformer Brief

## 1. Why Transformers
Older models (TF-IDF, Word2Vec, RNNs) either ignore word order and context or read
text one word at a time. A Transformer reads the whole sentence at once and lets every
word look at every other word. This is called **self-attention**. It trains in parallel
on GPUs and captures long-range meaning.

## 2. The pipeline, step by step
1. **Tokenisation**: text is split into sub-word tokens ("refunded" -> "refund", "##ed").
   Our DistilBERT used WordPiece; Gemini uses its own tokenizer; we estimate token counts
   with tiktoken for budgets and cost.
2. **Embeddings**: each token becomes a vector (768 numbers in DistilBERT).
3. **Positional encoding**: position information is added, because attention itself
   has no idea of word order.
4. **Self-attention**: every token creates three vectors: Query (what am I looking for),
   Key (what do I contain) and Value (what I pass on).
   `Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V`
   The softmax scores say how much each token should "listen" to every other token.
   Dividing by sqrt(d_k) keeps the scores stable.
5. **Multi-head attention**: several attention heads run in parallel. One head may track
   who did what, another may track negation, another may track amounts and dates.
6. **Feed-forward layer + residual connections + layer norm** after each attention block.
7. **Stacking**: these blocks are repeated (6 layers in DistilBERT, 12 in BERT-base).

## 3. Three model families
| Family | Attention | Examples | Used here for |
|---|---|---|---|
| Encoder-only | sees the whole sentence (both directions) | BERT, DistilBERT | Ticket intent classification, NER, embeddings |
| Decoder-only | sees only previous tokens (causal mask) | GPT, Gemini | Generating answers, document analysis |
| Encoder-decoder | encoder reads, decoder writes | T5, BART | Translation, summarisation |

## 4. Pretraining and fine-tuning
- **Pretraining** on huge text teaches general language: BERT predicts masked words,
  GPT-style models predict the next word.
- **Fine-tuning** adapts it to a task with a small labelled set. In Module 3 we
  fine-tuned DistilBERT on ~1,000 tickets in 9 minutes on CPU.
- **Distillation**: DistilBERT is a smaller student of BERT: about 40% smaller and 60%
  faster while keeping about 97% of its accuracy.

## 5. Evidence from this project
On ticket phrasings never seen in training, intent macro-F1 was:
TF-IDF 0.30, Word2Vec 0.15, custom PyTorch net 0.07, **DistilBERT 0.71**.
Only the pretrained Transformer understood that "credited back to our account"
means a refund, because attention plus pretraining give contextual word meaning.

## 6. Limits and how we handle them
| Limit | Our mitigation |
|---|---|
| Context window is finite | Chunking + retrieval (RAG); sliding-window chat history |
| Hallucination | Answer only from retrieved chunks, cite sources, "I don't have information on that" fallback |
| Cost grows with tokens | tiktoken counting, cost tracking, token caps |
| Rate limits (HTTP 429) | Exponential backoff + fallback model |
| Output format drift | JSON mode + Pydantic validation + self-correction (Module 4) |