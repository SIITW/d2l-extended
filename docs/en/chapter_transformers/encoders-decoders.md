<a id="sec_transformer"></a>

# Encoders, Decoders, and Cross-Attention

Every Transformer stack we have built so far has been a **causal decoder** ([sec_gpt](gpt.md#sec_gpt)): a triangular mask restricts token $i$ to attending to prefix positions $j \le i$, turning a single forward pass into $T$ parallel next-token predictions. Causal masking is essential when generating tokens one by one, since future tokens do not yet exist at inference time. When the *entire* input sequence is already available, as when embedding a document for retrieval, classifying tokens, encoding a source sentence for translation, or encoding an image patch grid ([sec_vision-transformer](vision-transformer.md#sec_vision-transformer)), forbidding position $i$ from reading positions $j > i$ discards half of the surrounding context.

Depending on which tokens are available at the start of the computation and whether the input and output belong to the same sequence, the same `TransformerBlock` ([sec_transformer-block](transformer-block.md#sec_transformer-block)) supports three canonical wirings ([Figure](#fig_three-wirings)):

1. **Encoder-only (bidirectional self-attention):** Every token attends to every token (`is_causal=False`), computing a context-aware representation of a complete input sequence in one pass (BERT ([Devlin et al. 2018](../references.md#bib-Devlin-Chang-Lee-ea-2018)), RoBERTa ([Liu et al. 2019](../references.md#bib-Liu-Ott-Goyal-ea-2019)), ViT ([Dosovitskiy et al. 2021](../references.md#bib-Dosovitskiy-Beyer-Kolesnikov-ea-2021))).
2. **Decoder-only (causal self-attention):** Each token attends only to itself and earlier positions (`is_causal=True`), supporting both prompt reading and autoregressive generation in a single homogeneous stack (GPT, Llama 3, Qwen3).
3. **Encoder--decoder (bidirectional encoder + causal decoder with cross-attention):** A bidirectional encoder maps a source sequence $\mathbf{X}_{\textrm{src}}$ to contextual representations $\mathbf{H}_{\textrm{enc}}$, and a causal decoder generates the target sequence $\mathbf{Y}_{\textrm{tgt}}$ one token at a time while querying $\mathbf{H}_{\textrm{enc}}$ through **cross-attention** (the original 2017 Transformer ([Vaswani et al. 2017](../references.md#bib-Vaswani-Shazeer-Parmar-ea-2017)), T5 ([Raffel et al. 2020](../references.md#bib-raffel2020exploring)), Whisper ([Radford et al. 2023](../references.md#bib-radford2023whisper))).

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

## Encoder, Decoder, and Encoder--Decoder Architectures

<a id="fig_three-wirings"></a>

![The three wirings and their attention patterns (query position runs downward, key position rightward; a filled cell means the query may attend to that key). Encoder-only: every token attends to every token. Decoder-only: each token attends only to itself and its past. Encoder--decoder: the source attends to itself bidirectionally, while each target token attends to the full source through cross-attention (light cells) and to its own past causally. The third panel hides one structural fact: its source rows and its target rows belong to two separate stacks, and every decoder block reads the output of the last encoder block.](../../../assets/en/img/mdl-transformers-three-wirings.svg)

**Figure.** The three wirings and their attention patterns (query position runs downward, key position rightward; a filled cell means the query may attend to that key). Encoder-only: every token attends to every token. Decoder-only: each token attends only to itself and its past. Encoder--decoder: the source attends to itself bidirectionally, while each target token attends to the full source through cross-attention (light cells) and to its own past causally. The third panel hides one structural fact: its source rows and its target rows belong to two separate stacks, and every decoder block reads the output of the last encoder block.

## Bidirectional Context and Masked-Token Prediction

### A Bidirectional Encoder

Removing the causal mask from `d2l.TransformerBlock` turns a causal stack into a **bidirectional Transformer encoder** (`TransformerEncoder`), mapping an input batch of token IDs (and an optional padding mask) to contextual representations of shape $(B, n, d)$:

```python
class TransformerEncoder(nn.Module):
    """Bidirectional encoder: embeddings plus unmasked pre-norm blocks."""
    def __init__(self, vocab_size, num_hiddens=128, num_heads=4, num_blks=4,
                 max_len=64):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, num_hiddens)
        self.pos_emb = nn.Embedding(max_len, num_hiddens)
        for emb in (self.token_emb, self.pos_emb):
            nn.init.normal_(emb.weight, std=0.02)
        self.blks = nn.ModuleList([
            d2l.TransformerBlock(num_hiddens, num_heads)
            for _ in range(num_blks)])
        self.norm = nn.RMSNorm(num_hiddens, eps=1e-5)

    def forward(self, X, mask=None):
        H = self.token_emb(X) + self.pos_emb(
            torch.arange(X.shape[1], device=X.device))
        for blk in self.blks:
            H = blk(H, mask)  # by default no mask: all tokens see all
        return self.norm(H)
```

### The Masked Language Modeling (MLM) Objective

Why can a bidirectional stack not be trained with the next-token prediction objective of [sec_gpt](gpt.md#sec_gpt)? The target of position $t$ is the token $x_{t+1}$, and that token is the input at position $t+1$. Without a mask, a single block already lets position $t$ attend to position $t+1$ and read its own target there ([Figure](#fig_mdl-transformers-leakage)), which collapses next-token prediction to a trivial copy.

<a id="fig_mdl-transformers-leakage"></a>

![Next-token prediction in one block. Without a mask, position 3 attends to every input, including $x_4$, which is its own target. With the causal mask it reads only positions 1 to 3.](../../../assets/en/img/mdl-transformers-leakage.svg)

**Figure.** Next-token prediction in one block. Without a mask, position 3 attends to every input, including $x_4$, which is its own target. With the causal mask it reads only positions 1 to 3.

**Masked Language Modeling (MLM)**, introduced in **BERT** ([Devlin et al. 2018](../references.md#bib-Devlin-Chang-Lee-ea-2018)), replaces next-token prediction with a cloze task: randomly select a subset of positions $M \subset \{1, \dots, n\}$ (typically $p = 15\%$ of tokens), replace each $x_i$ ($i \in M$) with a dedicated `<mask>` token ID in the corrupted input $\tilde{\mathbf{x}}$, and minimize the cross-entropy of reconstructing the original tokens *only at the masked positions* $i \in M$:

<a id="eq_mlm"></a>

$$
\mathcal{L}_{\textrm{MLM}}(\boldsymbol{\theta}) \;=\; -\frac{1}{|M|} \sum_{i \in M} \log P_{\boldsymbol{\theta}}(x_i \mid \tilde{\mathbf{x}}).
$$

We train a 4-block byte-level `MaskedLM` ($d = 128, H = 4, L = 4$) on the exact same WikiText-103 byte stream as in [sec_gpt](gpt.md#sec_gpt), reserving token ID `MASK = len(data.vocab)` ($256$) for `<mask>`:

```python
data = d2l.WikiText103(batch_size=64, num_steps=64)
MASK = len(data.vocab)  # id of the extra <mask> embedding row

def mask_tokens(X, p=0.15):
    mask = torch.rand(X.shape, device=X.device) < p
    return torch.where(mask, MASK, X), mask

class MaskedBytes:
    """The windows of data with masked bytes; labels -100 add no loss."""
    def __init__(self, data):
        self.data = data

    def train_dataloader(self):
        return self.masked(self.data.train_dataloader())

    def val_dataloader(self):
        return self.masked(self.data.val_dataloader())

    def masked(self, batches):
        for X, _ in batches:
            Xm, mask = mask_tokens(X)
            yield Xm, torch.where(mask, X, -100)

class MaskedLM(nn.Module):
    """An encoder with an output head tied to its token embedding."""
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, X):
        return F.linear(self.encoder(X), self.encoder.token_emb.weight)

device = d2l.try_gpu()
model = MaskedLM(TransformerEncoder(len(data.vocab) + 1)).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3,
                              weight_decay=0.0)
losses = d2l.train_steps(model, MaskedBytes(data), optimizer, 2000)
print('masked loss at step 500/1000/2000: ' + '/'.join(
    f'{sum(losses[k-50:k]) / 50:.2f}' for k in (500, 1000, 2000)))
```

<a id="subsec_mlm-loss-by-position"></a>

### Loss by Available Context

In [subsec_gpt-rnn-baseline](gpt.md#subsec_gpt-rnn-baseline), a causal language model's per-position validation loss decreased monotonically from left ($t = 0$, one byte of context) to right ($t = T - 1$, full prefix context). What does `loss_by_position` look like for a bidirectional `MaskedLM` when we evaluate reconstruction loss at each window position $t \in \{0, \dots, n-1\}$?

```python
def loss_by_position(model, batches):
    """Mean loss at each window position over the labels that are not -100,
    and the fraction of those labels predicted exactly."""
    device = next(model.parameters()).device
    model.eval()
    total = count = correct = 0
    with torch.no_grad():
        for X, Y in batches:
            X, Y = X.to(device), Y.to(device)
            logits, scored = model(X), Y != -100
            total += F.cross_entropy(logits.transpose(1, 2), Y,
                                     reduction='none').sum(0)  # 0 at -100
            count += scored.sum(0)
            correct += ((logits.argmax(-1) == Y) & scored).sum()
    return (total / count).cpu(), float(correct / count.sum())

def show(losses):
    return ' '.join(f'{float(v):.2f}' for v in losses)

masked = MaskedBytes(data)
pos_loss, accuracy = loss_by_position(model, masked.val_dataloader())
interior = slice(16, 48)  # positions 16 to 47 of the 64
print(f'masked accuracy {accuracy:.2f}')
print(f'loss at positions 0-3: {show(pos_loss[:4])}; 60-63: '
      f'{show(pos_loss[-4:])}; interior mean {pos_loss[interior].mean():.2f}')
```

The bidirectional encoder traces a symmetric **bathtub (U-shaped) curve**: every interior position enjoys both left and right context (about 1.5–1.6 nats/byte), and loss rises only at the two window edges ($t \approx 0$ and $t \approx n-1$, about 2.4 nats/byte) where one side of the context is cut off by the window boundary. Evaluating `model` on a masked sentence shows how right context disambiguates missing interior bytes:

```python
snippet = 'Homarus gammarus , known as the European lobster or common '
ids = torch.tensor(data.vocab.encode(snippet), device=device)[None]
for pos in (11, 22, 28):
    Xm = ids.clone()
    Xm[0, pos] = MASK
    with torch.no_grad():
        logits = model(Xm)
    probs = F.softmax(logits[0, pos], -1)
    top = probs.topk(3)
    shown = snippet[:pos] + '_' + snippet[pos + 1:]
    print(f'{shown[:40]!r}... -> '
          + ', '.join(f'{data.vocab.decode([int(i)])!r} {p:.2f}'
                      for p, i in zip(top.values, top.indices)))
```

## Cross-Attention in an Encoder--Decoder

<a id="subsec_reversal-task"></a>

### A Sequence-to-Sequence Task with Known Alignment

To study an **encoder--decoder** ([Figure](#fig_three-wirings), right) on a clean sequence-to-sequence alignment problem, we train on string reversal over an alphabet of $V = 16$ letters (`a`--`p`) and length $T = 12$: given source string $\mathbf{x} = (x_1, \dots, x_T)$, the decoder receives $\textrm{dec\_in} = (\texttt{<bos>}, x_T, x_{T-1}, \dots, x_2)$ and predicts the reversed string $\mathbf{y} = (x_T, x_{T-1}, \dots, x_1)$:

```python
V, T = 16, 12   # 16 letters, strings of length 12
BOS = V         # decoder start token

def sample_batch(batch_size, device):
    src = torch.randint(0, V, (batch_size, T), device=device)
    tgt = src.flip(1)
    dec_in = torch.cat([torch.full((batch_size, 1), BOS, device=device),
                        tgt[:, :-1]], 1)
    return src, dec_in, tgt

def to_str(ids):
    return ''.join(chr(ord('a') + int(i)) for i in ids)

src, dec_in, tgt = sample_batch(1, device)
print(f'source {to_str(src[0])!r} -> target {to_str(tgt[0])!r}')
```

### The Decoder Block and `EncoderDecoder`

A `DecoderBlock` inserts a **cross-attention** sublayer (`d2l.MultiHeadAttention`) between causal self-attention and the SwiGLU FFN. In cross-attention, **queries come from the decoder** ($\mathbf{Q} = \textrm{Norm}(\mathbf{Y})\mathbf{W}_q \in \mathbb{R}^{B \times T_{\textrm{dec}} \times d}$) while **keys and values come from the top of the encoder** ($\mathbf{K} = \mathbf{H}_{\textrm{enc}}\mathbf{W}_k \in \mathbb{R}^{B \times T_{\textrm{src}} \times d}$, $\mathbf{V} = \mathbf{H}_{\textrm{enc}}\mathbf{W}_v \in \mathbb{R}^{B \times T_{\textrm{src}} \times d}$). Because the entire encoded source $\mathbf{H}_{\textrm{enc}}$ exists before decoding begins, cross-attention uses **no causal mask**:

```python
class DecoderBlock(nn.Module):
    """Pre-norm decoder block: causal self-attention, cross-attention,
    FFN."""
    def __init__(self, num_hiddens, num_heads):
        super().__init__()
        self.norm1 = nn.RMSNorm(num_hiddens, eps=1e-5)
        self.norm2 = nn.RMSNorm(num_hiddens, eps=1e-5)
        self.norm3 = nn.RMSNorm(num_hiddens, eps=1e-5)
        self.self_attention = d2l.MultiHeadAttention(num_hiddens, num_heads)
        self.cross_attention = d2l.MultiHeadAttention(num_hiddens, num_heads)
        self.ffn = d2l.FeedForward(num_hiddens)

    def forward(self, X, enc, mask=None, cross_mask=None):
        if mask is None:  # causal self-attention
            mask = d2l.causal_mask(X.shape[1], device=X.device)
        Y = self.norm1(X)
        X = X + self.self_attention(Y, Y, Y, mask)
        X = X + self.cross_attention(self.norm2(X), enc, enc, cross_mask)
        return X + self.ffn(self.norm3(X))
```

`EncoderDecoder` pairs a `TransformerEncoder` with a stack of `DecoderBlock` layers and a linear output head. Notice that `decode(dec_in, enc)` takes the precomputed encoder output `enc`, so during autoregressive generation the encoder runs **only once** on the source sequence while `decode` steps through the target tokens:

```python
class EncoderDecoder(nn.Module):
    """A causal decoder cross-attending into a bidirectional encoder."""
    def __init__(self, vocab_size, num_hiddens=128, num_heads=4,
                 num_blks=1, max_len=64):
        super().__init__()
        self.encoder = TransformerEncoder(vocab_size, num_hiddens,
                                          num_heads, num_blks, max_len)
        self.tgt_emb = nn.Embedding(vocab_size, num_hiddens)
        self.pos_emb = nn.Embedding(max_len, num_hiddens)
        for emb in (self.tgt_emb, self.pos_emb):
            nn.init.normal_(emb.weight, std=0.02)
        self.blks = nn.ModuleList([DecoderBlock(num_hiddens, num_heads)
                                   for _ in range(num_blks)])
        self.norm = nn.RMSNorm(num_hiddens, eps=1e-5)
        self.head = nn.Linear(num_hiddens, vocab_size, bias=False)

    def decode(self, dec_in, enc):
        H = self.tgt_emb(dec_in) + self.pos_emb(
            torch.arange(dec_in.shape[1], device=dec_in.device))
        for blk in self.blks:
            H = blk(H, enc)
        return self.head(self.norm(H))

    def forward(self, src, dec_in):
        return self.decode(dec_in, self.encoder(src))
```

### Training and Autoregressive Decoding

Training `EncoderDecoder` for 300 steps on random batches of 128 strings and running greedy autoregressive decoding (`reverse`) achieves near-perfect exact-string reversal:

```python
def train_reversal(model, num_steps=300):
    """Train on fresh batches of 128 strings; return the loss of each step."""
    optimizer = d2l.LMOptimizer(model, lr=1e-3, num_steps=num_steps,
                                warmup=0, weight_decay=0.0)
    losses = []
    for step in range(num_steps):
        src, dec_in, tgt = sample_batch(128, device)
        logits = model(src, dec_in)
        loss = F.cross_entropy(logits.flatten(0, 1), tgt.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())  # Stays on the device
    return torch.stack(losses).tolist()  # One transfer at the end

seq2seq = EncoderDecoder(V + 1).to(device)
losses = train_reversal(seq2seq)
print('loss at step 25/50/100/200/300: ' + '/'.join(
    f'{sum(losses[k-10:k]) / 10:.3f}' for k in (25, 50, 100, 200, 300)))
```

At inference time, `reverse(model, src)` encodes the source sequence once and greedily decodes one target token per step from `<bos>`, achieving near-perfect exact-string match on $1{,}000$ held-out random strings:

```python
def reverse(model, src):
    """Greedy decoding: the encoder runs once, the decoder once per token."""
    model.eval()
    with torch.no_grad():
        enc = model.encoder(src)
        out = torch.full((len(src), T + 1), BOS, device=src.device)
        for t in range(T):
            logits = model.decode(out[:, :t + 1], enc)
            out[:, t + 1] = logits[:, -1].argmax(-1)
    return out[:, 1:]

src, _, tgt = sample_batch(1000, device)
pred = reverse(seq2seq, src)
print(f'exact match on 1000 fresh strings: '
      f'{(pred == tgt).all(-1).float().mean():.3f}')
print(f'source {to_str(src[0])!r} -> predicted {to_str(pred[0])!r}')
```

<a id="subsec_reading-alignment"></a>

### Reading Cross-Attention Alignment

In string reversal, target step $t$ outputs source token $T - 1 - t$. Does the cross-attention weight matrix therefore have to concentrate on the anti-diagonal $(t, T - 1 - t)$? Let us compare our trained `EncoderDecoder`, with one encoder block and one decoder block (`with` encoder self-attention), against an otherwise identical model whose encoder has no blocks, only its embeddings (`without`, so encoder position $j$ can only hold information about source token $j$):

```python
def reversal_model(self_attention=True):
    model = EncoderDecoder(V + 1).to(device)
    if not self_attention:  # the encoder keeps embeddings and positions
        model.encoder = TransformerEncoder(V + 1, num_blks=0).to(device)
    train_reversal(model)
    return model

def alignment(model):
    """Exact match on 1000 fresh strings; the head-averaged cross-attention
    of 256 strings, and how often its largest weight in a row falls on the
    true source position."""
    src, _, tgt = sample_batch(1000, device)
    match = (reverse(model, src) == tgt).all(-1).float().mean()
    with torch.no_grad():
        src, dec_in, _ = sample_batch(256, device)
        model(src, dec_in)
    maps = model.blks[0].cross_attention.attention_weights.mean(1)
    want = torch.arange(T - 1, -1, -1, device=device)  # row t: column T-1-t
    return match, (maps.argmax(-1) == want).float().mean(), maps[0].cpu()
```

Running six independent seeds of both `with` and `without` encoder self-attention and plotting the least anti-diagonally aligned cross-attention heatmap from each group contrasts direct positional lookup against multi-layer routing:

```python
encoders = {'with': [seq2seq] + [reversal_model() for _ in range(5)],
            'without': [reversal_model(False) for _ in range(6)]}
maps, titles = [], []
for name, models in encoders.items():
    runs = [alignment(m) for m in models]
    print(f'encoder {name} self-attention, six runs')
    print('  exact match:', ' '.join(f'{m:.3f}' for m, _, _ in runs))
    print('  rows on the true source position:',
          ' '.join(f'{100 * h:.0f}%' for _, h, _ in runs))
    _, hit, least = min(runs, key=lambda run: run[1])  # the least aligned
    maps.append(least)
    titles.append(f'{name}: {100 * hit:.0f}% of rows')
d2l.show_heatmaps(d2l.stack(maps)[None], xlabel='source position',
                  ylabel='target position', titles=titles, figsize=(6, 3),
                  cmap='Blues')
```

When the encoder has no self-attention (`without`), cross-attention *must* look directly at the anti-diagonal $(t, T - 1 - t)$ to retrieve source token $T - 1 - t$. When the encoder includes bidirectional self-attention (`with`), the encoder layers can already route or reorganize source information across positions before cross-attention reads $\mathbf{H}_{\textrm{enc}}$—a classic reminder ([Jain and Wallace 2019](../references.md#bib-Jain-Wallace-2019)) that raw attention weights in a multi-layer network reflect inter-layer routing rather than a direct token-to-token attribution map.

## Cross-Attention as an Interface: Fixed-Size Latent Bottlenecks

Because cross-attention requires only that queries $\mathbf{Q} \in \mathbb{R}^{B \times M \times d}$ and key--values $\mathbf{K}, \mathbf{V} \in \mathbb{R}^{B \times N \times d}$ share feature width $d$, it can decouple internal processing length $M$ from raw input length $N$ ([Figure](#fig_latent-bottleneck)).

<a id="fig_latent-bottleneck"></a>

![A latent bottleneck with input length $N$, $M$ learned latents, width $d$, and $L$ latent blocks. Every latent reads every input (shaded band); the read of one latent is drawn in full. One cross-attention read has mixing cost $O(MNd)$; each subsequent latent self-attention layer has mixing cost $O(M^2d)$, for $O(LM^2d)$ across the stack. These terms hold batch size, head count, and width fixed and omit projections and FFNs.](../../../assets/en/img/mdl-transformers-latent-bottleneck.svg)

**Figure.** A latent bottleneck with input length $N$, $M$ learned latents, width $d$, and $L$ latent blocks. Every latent reads every input (shaded band); the read of one latent is drawn in full. One cross-attention read has mixing cost $O(MNd)$; each subsequent latent self-attention layer has mixing cost $O(M^2d)$, for $O(LM^2d)$ across the stack. These terms hold batch size, head count, and width fixed and omit projections and FFNs.

In **Perceiver** ([Jaegle et al. 2021](../references.md#bib-Jaegle-Gimeno-Brock-ea-2021)) (and multimodal vision--language resamplers ([Alayrac et al. 2022](../references.md#bib-alayrac2022flamingo))), a learned array of $M \ll N$ latent query vectors $\mathbf{Z}_0 \in \mathbb{R}^{M \times d}$ cross-attends to an $N$-token input $\mathbf{X} \in \mathbb{R}^{B \times N \times d}$ in $O(M N d)$ operations, after which $L$ self-attention blocks process the compact latent array of length $M$ in $O(L M^2 d)$ operations instead of $O(L N^2 d)$:

```python
class PerceiverEncoder(nn.Module):
    """M learned latents cross-attend into the input, then process among
    themselves."""
    def __init__(self, num_latents, num_hiddens, num_heads=4, num_blks=2):
        super().__init__()
        self.latents = nn.Parameter(
            0.02 * torch.randn(num_latents, num_hiddens))
        self.norm_q = nn.RMSNorm(num_hiddens, eps=1e-5)
        self.cross_attention = d2l.MultiHeadAttention(num_hiddens, num_heads)
        self.blks = nn.ModuleList([
            d2l.TransformerBlock(num_hiddens, num_heads)
            for _ in range(num_blks)])
        self.norm = nn.RMSNorm(num_hiddens, eps=1e-5)

    def forward(self, X):
        Z = self.latents.expand(X.shape[0], -1, -1)
        Z = Z + self.cross_attention(self.norm_q(Z), X, X)  # O(MN)
        for blk in self.blks:
            Z = blk(Z)                                       # O(M^2)
        return self.norm(Z)
```

<a id="subsec_encdec-choosing"></a>

## Choosing Among the Three Wirings

* **Encoder-only (`is_causal=False`)** gives every token full bidirectional context in a single pass, making it the standard backbone for dense text embeddings, reranking, token classification, and non-autoregressive vision backbones ([sec_vision-transformer](vision-transformer.md#sec_vision-transformer)).
* **Decoder-only (`is_causal=True`)** trains on $100\%$ of sequence tokens via next-token prediction (versus $15\%$ in MLM) and processes prompts and generated continuations in a single unified parameter stack and KV cache ([sec_kv-cache](kv-cache.md#sec_kv-cache)), making it the dominant architecture for general-purpose language models.
* **Encoder--decoder (with cross-attention)** shines when the input and output have different modalities or lengths—such as speech spectrograms to text in Whisper ([Radford et al. 2023](../references.md#bib-radford2023whisper)), or high-resolution visual/sensor arrays compressed through a fixed-size latent cross-attention interface ([Figure](#fig_latent-bottleneck)).

## Summary

The same `TransformerBlock` can be wired as a **bidirectional encoder** (`is_causal=False`), a **causal decoder** (`is_causal=True`), or a **cross-attending encoder--decoder** ([Figure](#fig_three-wirings)). Because unmasked self-attention lets every position read its own target under next-token prediction, bidirectional encoders are trained with **Masked Language Modeling (MLM)** ([Eq.](#eq_mlm)), producing a symmetric U-shaped `loss_by_position` curve across the window. In an **encoder--decoder**, each `DecoderBlock` interleaves causal target self-attention with **cross-attention** (decoder queries attending to encoder keys and values) and a position-wise FFN, so the encoder runs once on the source while the decoder steps autoregressively. More generally, cross-attention with $M \ll N$ learned query vectors (`PerceiverEncoder`) compresses an $N$-token input into an $M$-token latent bottleneck in $O(M N d + L M^2 d)$ time ([Figure](#fig_latent-bottleneck)).

## Exercises

1. **BERT's 80 / 10 / 10 masking recipe.** `mask_tokens` replaces every selected position ($15\%$ of bytes) with `<mask>`. Because `<mask>` never appears at fine-tuning or inference time, [Devlin et al. (2018)](../references.md#bib-Devlin-Chang-Lee-ea-2018) replace selected tokens with `<mask>` $80\%$ of the time, with a uniformly random vocabulary token $10\%$ of the time, and leave the original token unchanged $10\%$ of the time. Implement this 80 / 10 / 10 rule in `mask_tokens` and explain why keeping $10\%$ unmasked and $10\%$ random forces the encoder to maintain accurate representations at *unmasked* tokens as well as `<mask>` tokens.
   <a id="ex_encdec-masking-recipe"></a>

2. **Padding masks on ragged sequence-to-sequence batches.** When a batch contains variable-length source strings of lengths $(s_1, \dots, s_B) \le S$ and target strings of lengths $(t_1, \dots, t_B) \le T_{\textrm{dec}}$, three boolean masks are needed: (a) a $(B, 1, S, S)$ encoder padding mask, (b) a $(B, 1, T_{\textrm{dec}}, T_{\textrm{dec}})$ decoder causal + padding mask, and (c) a $(B, 1, T_{\textrm{dec}}, S)$ rectangular cross-attention source-padding mask. Write a helper `make_seq2seq_masks(src_len, tgt_len, S, T_dec)` that constructs all three masks and verify that appending padded tokens to `src` in `EncoderDecoder` does not alter the non-padded decoder logits.
   <a id="ex_encdec-padding"></a>

3. **Varying the MLM masking fraction $p$.** Train `MaskedLM` for 2,000 steps at masking fractions $p \in \{0.05, 0.15, 0.30, 0.50\}$ and evaluate all four models on the same $p = 0.15$ validation set `masked.val_dataloader()`. How does $p$ trade off the number of supervised gradient signals per batch against the amount of uncorrupted context available around each mask?

4. **Forward vs. backward direction of time in causal and bidirectional models.** A causal language model processes text left-to-right ($x_1 \to x_n$). Reverse every byte window in `WikiText103` so a causal model predicts right-to-left ($x_n \to x_1$), train for 1,000 steps, and compare its average per-byte validation loss and its `loss_by_position` curve against the left-to-right causal model and the bidirectional `MaskedLM`. Why is the total joint log-likelihood $\sum_{t=1}^n \log P(x_t \mid \textrm{past})$ theoretically invariant to time reversal, and where does the bidirectional model gain its advantage over both one-sided directions?
   <a id="ex_encdec-times-arrow"></a>

5. **Content-addressed vs. position-addressed cross-attention alignment.** In our string reversal experiment, every letter in a random string can repeat, so position is required to distinguish duplicate letters. Modify `sample_batch` so each length-12 string is a random permutation of 12 *distinct* letters, and train `EncoderDecoder` with the position term removed from the encoder's forward pass. Why does a 1-layer encoder without position embeddings fail on string reversal even when all 12 letters are distinct, whereas a sorting task (outputting the input letters in alphabetical order `a..p`) succeeds without any encoder positional embeddings?
   <a id="ex_encdec-depth-heads"></a>

6. **Perceiver IO for sequence-to-sequence reversal.** Perceiver IO ([Jaegle et al. 2022](../references.md#bib-Jaegle-Borgeaud-Alayrac-ea-2022)) pairs a `PerceiverEncoder` ($M$ learned latent queries attending to the $N$-token input) with a cross-attention **decoder** in which $N_{\textrm{out}}$ target position embeddings $\mathbf{Q}_{\textrm{out}} \in \mathbb{R}^{N_{\textrm{out}} \times d}$ cross-attend to the $M$ latent vectors $\mathbf{Z}^{(L)} \in \mathbb{R}^{B \times M \times d}$. Build a `PerceiverAutoencoder` that encodes a 12-letter string into $M \in \{2, 4, 8, 12\}$ latents ($d = 128$) and decodes the reversed string in one parallel cross-attention readout pass. How does reversal accuracy vary with the bottleneck size $M$?
   <a id="ex_encdec-perceiver-reversal"></a>

[Discussions](https://d2l.discourse.group/t/36777)
