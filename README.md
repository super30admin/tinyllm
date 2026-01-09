# Week 10 — Day 3: Transformer Lab — Tiny Autoregressive LM (Offline)

## Goal
Build a **tiny autoregressive language model** end-to-end on a small offline corpus.

You will implement (in NumPy):
- character vocabulary + encoding/decoding
- next-token dataset construction (teacher forcing)
- a minimal **causal self-attention** model
- cross-entropy loss + sampling (generation)

This is a “systems + math” lab: correct masking, shapes, and stable training.

## Outcome
By the end you will be able to:
- Explain autoregressive training (predict next token given previous tokens)
- Implement causal masking and verify it prevents “seeing the future”
- Implement a tiny attention-based LM forward pass
- Backprop through softmax + attention and train with SGD/Adam
- Sample from the model to generate text

## How to Start
Open:
- `tinylm_student_lab.ipynb`

Run top-to-bottom.

## Lab Rules
- Offline-only.
- No hardcoded outputs.
- Deterministic RNG.
- Keep model small so it runs quickly.

## Out of Scope
- Large-scale training
- Tokenization beyond character-level
- Multi-layer Transformers / KV cache (later)

## Dataset + Why
We use a tiny built-in character corpus so the notebook is always runnable.

---

## Sections / Tasks

### 0 — Data + vocab
- Build `stoi/itos`
- Encode text into integers

### 1 — Next-token batches
- Create `(X, Y)` where `Y[t] = X[t+1]`

### 2 — Model forward
- Embedding lookup
- Causal attention
- Output logits per time step

### 3 — Loss
- Stable `log_softmax`
- Cross-entropy over all tokens

### 4 — Backprop + training
- Implement gradients for parameters
- Train and show loss decreases

### 5 — Sampling
- Greedy or stochastic sampling
- Generate a short continuation

---

## Checkpoint Questions
1. Why do we need a causal mask?
2. What is teacher forcing?
3. Where does O(T^2) come from in attention?
4. What failure modes appear when the LR is too large?

## Interview Angles / Gotchas
- Masking must occur **before** softmax.
- Softmax stability (subtract max) matters.
- Off-by-one in shifting targets is very common.

## Submission Expectations
- Completed notebook
- Loss decreases
- Model can generate text (even if not great)

## Stretch Problems
- Add multi-head attention.
- Add learned positional embeddings.
- Add AdamW + gradient clipping.
