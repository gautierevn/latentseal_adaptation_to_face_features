# LatentSeal Text Conditioning: Full Architecture

The system has two independent models: a **text autoencoder** (`TextCompressor`) and an image **watermarker** (TorchScript encoder/decoder). This document covers how the text side works end to end, going deep into Q, K, V mechanics.

---

## 1. The Encoder — ModernBERT → CLS → z

**Source:** `latseal/_text_compressor.py`, lines 68–97

```
text ──► tokenizer ──► input_ids [B, seq_len]
                                │
                    ModernBERT (bidirectional transformer)
                    ┌─────────────────────────────────────┐
                    │  self-attention × N layers           │
                    │  last_hidden_state: [B, seq_len, 768]│
                    └────────────────┬────────────────────┘
                                     │  [:, 0, :]   ← [CLS] is position 0
                                     ▼
                              pooled: [B, 768]
                                     │
                           Linear(768 → 256)
                                     │
                           F.normalize(dim=-1)
                                     ▼
                              z: [B, 256]  ← unit vector on S^255
```

Key lines in source:
```python
pooled = last_hidden_state[:, 0, :]          # CLS extraction (line 82)
z = self.projection(pooled)                  # Linear(768 → 256)
z = F.normalize(z, dim=-1)                   # project onto unit sphere
```

### LoRA adaptation on ModernBERT

**Source:** `latseal/autoencoder.py`, lines 77–85

ModernBERT's four weight matrices are LoRA-adapted:

| Target module | Role |
|---|---|
| `attn.Wqkv` | Fused Q, K, V projection inside ModernBERT self-attention |
| `attn.Wo` | Output projection of ModernBERT self-attention |
| `mlp.Wi` | FFN input projection (gated MLP) |
| `mlp.Wo` | FFN output projection |

LoRA config: `r=32`, `lora_alpha=64` → effective scale = α/r = 2.0.

Each adapted weight becomes `W_base + B·A` where `B ∈ ℝ^{768×32}`, `A ∈ ℝ^{32×768}` are the fine-tuned deltas. The base ModernBERT weights are frozen; only the LoRA factors are updated during training.

---

## 2. The Decoder — Autoregressive from z

**Source:** `latseal/_text_compressor.py`, lines 99–174

### Architecture

```python
TransformerDecoder(
    d_model         = 256,
    nhead           = 8,        # head_dim = 256 / 8 = 32
    dim_feedforward = 2048,     # hidden_dim (512) × 4
    num_layers      = 10,
    dropout         = 0.0,
    batch_first     = True,
)
decoder_embedding  = nn.Embedding(vocab_size, 256)
output_projection  = nn.Linear(256, vocab_size)
```

### Autoregressive generation loop (`generate`, line 99)

```
Start: curr_tokens = [CLS_id]   ← BOS token

Step t (t = 1 .. max_length - 1):
  tgt_emb  = decoder_embedding(curr_tokens)        # [B, t, 256]
  memory   = z.unsqueeze(1).expand(-1, t, -1)      # [B, t, 256]  ← z broadcast
  causal_mask = upper-triangular -inf matrix [t, t]

  decoded  = TransformerDecoder(tgt=tgt_emb,
                                memory=memory,
                                tgt_mask=causal_mask)   # [B, t, 256]

  logits   = output_projection(decoded)            # [B, t, vocab_size]
  next_tok = logits[:, -1, :].argmax(dim=-1)       # greedy, last position only
  curr_tokens = cat([curr_tokens, next_tok], dim=1)

Return curr_tokens  # [B, max_length]
```

---

## 3. Q, K, V Mechanics — Layer by Layer

Each of the 10 `TransformerDecoderLayer`s has two attention sub-layers followed by an FFN.

### Sub-layer A — Masked Self-Attention (causal)

```
Input: tgt_emb  [B, seq_len, 256]

Q = W_Q · tgt_emb     shape: [B, 8, seq_len, 32]
K = W_K · tgt_emb     shape: [B, 8, seq_len, 32]
V = W_V · tgt_emb     shape: [B, 8, seq_len, 32]

Scores = Q · Kᵀ / √32                  [B, 8, seq_len, seq_len]
       + causal_mask                    (upper triangle → -inf)
                                        → token i attends only to positions 0..i

Attn  = softmax(Scores)
Out_A = Attn · V                        [B, 8, seq_len, 32]
      → reshape → [B, seq_len, 256]
      + residual(tgt_emb)               ← residual connection
      → LayerNorm
```

Standard GPT-style causal self-attention. Each generated token attends to all previous tokens but not future ones.

---

### Sub-layer B — Cross-Attention (conditioning on z)

```
Q = W_Q · Out_A                        [B, 8, seq_len, 32]  ← from decoder
K = W_K · memory                       [B, 8, seq_len, 32]  ← from z
V = W_V · memory                       [B, 8, seq_len, 32]  ← from z
```

**The key trick** (`decode_step`, line 135):

```python
memory = z.unsqueeze(1).expand(-1, seq_len, -1)   # [B, seq_len, 256]
```

`z` (a single 256-D vector) is repeated `seq_len` times to fill the memory dimension. This means **every K position and every V position is the same vector**. Therefore:

```
Scores[i, k] = Q_i · K_k / √32   ← same value for all k (K_k are all equal)
softmax → uniform weight 1/seq_len for every key position

Output_i = Σ_k (1/seq_len) · V_k = V   (all V_k identical)
         = W_V · z + bias               ← independent of position i
```

**Consequence:** The cross-attention output at every decoder position `i` is the same fixed vector `W_V · z`. This is a **constant additive bias** injected through the residual connection at every layer. Position-to-position variation comes entirely from the self-attention branch (Sub-layer A), which conditions on previously generated tokens.

After 10 layers of this, `z` is deeply woven into the decoder representations via 10 independent cross-attention projections `W_V^{(l)} · z`, each followed by FFN non-linearities and residuals.

> **Note on expand vs unsqueeze(1):** Using `z.unsqueeze(1)` (memory of length 1) would be mathematically identical — softmax over a single key gives weight 1.0. The expand to `seq_len` is likely a historical implementation choice or for shape compatibility; the information content is the same.

---

### Sub-layer C — Feed-Forward Network

```
FFN(x) = Linear(2048 → 256, ReLU(Linear(256 → 2048, x)))
        + residual(x)
        → LayerNorm
```

Applied independently at each sequence position after cross-attention.

---

## 4. Complete Forward Pass

```
"i love banana"
    │
    ▼  ModernBERT tokenizer
input_ids  [1, seq_len]
attention_mask  [1, seq_len]
    │
    ▼  ModernBERT encoder (LoRA-adapted)
       bidirectional self-attention × N layers
       [attn.Wqkv, attn.Wo, mlp.Wi, mlp.Wo all LoRA-patched]
last_hidden_state  [1, seq_len, 768]
    │
    ▼  [:, 0, :]   CLS token extraction
pooled  [1, 768]
    │
    ▼  Linear(768 → 256)  +  F.normalize
z  [1, 256]    ← unit vector on S^255

    │
    ▼  Autoregressive decode  (max_length = 30 steps)
    │
    │  t=1: tgt=[CLS],       memory=z.expand(1,1,256)
    │  t=2: tgt=[CLS, tok1], memory=z.expand(1,2,256)
    │  ...
    │  At each step, each TransformerDecoderLayer runs:
    │    1. Masked Self-Attn(Q=tgt, K=tgt, V=tgt)   [causal]
    │    2. Cross-Attn(Q=decoder, K=z_rep, V=z_rep) [z injected]
    │    3. FFN(2048)
    │
    ▼
token_ids  [1, 30]
    │
    ▼  tokenizer.batch_decode
"i love banana"
```

---

## 5. Image Watermarking (separate pipeline)

**Source:** `latseal/watermark.py`

The image side is completely decoupled from the text autoencoder. The weights are compiled TorchScript blobs — their internal architecture is not visible in Python source — but the interface is:

```python
# Embedding
imgw = encoder(image_tensor, message)    # message = z  [1, 256]

# Detection
z_extracted = decoder(image_tensor)[0]  # recovers z from pixels
z_extracted = F.normalize(z_extracted, dim=-1)
```

`z` can come from anywhere: `ls.encode("some text")`, `ls.random_message()`, or (as in this project) a projected ArcFace embedding. Once you have a 256-D unit vector, the image watermarker is agnostic to its origin.

### Secret key rotation

**Source:** `latseal/rotation.py` (used in `watermark.py` lines 99, 134)

Before embedding, `z` is rotated by a deterministic orthogonal matrix derived from the secret key:

```python
message = _secret_rotation(message, secret_key)          # embed side
dec     = _secret_rotation(dec, secret_key, inverse=True) # detect side
```

This ensures that the watermark is key-locked: detecting without the correct key returns a random-looking vector.

---

## 6. Auxiliary Components

### `proj` head (unused at inference)

```python
self.proj = nn.Sequential(
    nn.Linear(256, 256),
    nn.ReLU(),
    nn.Linear(256, 256),
)
```

Defined in `TextCompressor.__init__` but never called by `encode()`, `decode()`, or `generate()`. This is a contrastive projection head used during training (e.g., SimCLR / NT-Xent loss) and discarded at inference.

### Causal mask generation (`_generate_causal_mask`, line 171)

```python
mask = torch.triu(torch.ones(sz, sz), diagonal=1).bool()
return mask.float().masked_fill(mask, float("-inf"))
```

Upper triangular matrix with `-inf` above the diagonal. Added to attention logits before softmax so future positions are zeroed out.

---

## 7. Summary of Tensor Shapes

| Tensor | Shape | Description |
|---|---|---|
| `input_ids` | `[B, seq_len]` | Tokenized text (max 30 tokens) |
| `last_hidden_state` | `[B, seq_len, 768]` | ModernBERT output |
| `pooled` (CLS) | `[B, 768]` | Position-0 hidden state |
| `z` | `[B, 256]` | Unit-norm latent, the "message" |
| `memory` | `[B, t, 256]` | z broadcast to decoder seq len |
| `tgt_emb` | `[B, t, 256]` | Decoder token embeddings |
| Q (self-attn) | `[B, 8, t, 32]` | Query from decoder states |
| K, V (self-attn) | `[B, 8, t, 32]` | Key/value from decoder states |
| Q (cross-attn) | `[B, 8, t, 32]` | Query from self-attn output |
| K, V (cross-attn) | `[B, 8, t, 32]` | Key/value — all rows = `W·z` |
| `decoded` | `[B, t, 256]` | Decoder output after 10 layers |
| `logits` | `[B, t, vocab_size]` | Token probability logits |
