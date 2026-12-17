<a id="sec_positional-information"></a>

# Positional Information

The sentences *"dog bites man"* and *"man bites dog"* contain the same three
words. Passed through the unmasked self-attention layer of
[sec_multihead-attention](multihead-attention.md#sec_multihead-attention), they produce the exact same output vectors
in permuted order, because attention weights depend solely on token content.
To distinguish word order, positional information must be injected into the
representation or the scoring rule.

Positional schemes fall into three main families: adding a position vector
$\mathbf{p}_i$ to each token embedding, rotating queries and keys by
position-dependent angles (*rotary position embeddings*, RoPE), or
subtracting a distance penalty from the attention scores (*ALiBi*). While all
three distinguish positions within the training context length, they behave
very differently when asked to extrapolate to longer sequences. We first
formalize the permutation symmetry of self-attention, then construct and
compare five positional schemes on a two-layer attention-only byte language
model (`TinyCharLM`) trained at length $128$ and evaluated up to length $512$.

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="subsec_pos-ignores-order"></a>

## Permutation Equivariance

Let $\mathbf{X} \in \mathbb{R}^{n \times d}$ hold $n$ token vectors and let
$f(\mathbf{X}) = \mathrm{softmax}(\mathbf{S})\,\mathbf{X}\mathbf{W}_v$ with
$\mathbf{S} = \mathbf{X}\mathbf{W}_q(\mathbf{X}\mathbf{W}_k)^\top/\sqrt{d_h}$
denote unmasked self-attention ([sec_multihead-attention](multihead-attention.md#sec_multihead-attention)) with dropout
disabled. Reordering the $n$ tokens corresponds to multiplying $\mathbf{X}$
from the left by an $n \times n$ permutation matrix $\boldsymbol{\Pi}$.

**Proposition (Permutation Equivariance).** For every permutation matrix
$\boldsymbol{\Pi}$, $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi}
f(\mathbf{X})$.

**Proof.** Because linear projections act row-wise,
$(\boldsymbol{\Pi}\mathbf{X})\mathbf{W} = \boldsymbol{\Pi}(\mathbf{X}\mathbf{W})$
for $\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$. The score matrix becomes
$\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top$. Because row-wise softmax
commutes with row and column permutations,
$\mathrm{softmax}(\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top) =
\boldsymbol{\Pi}\, \mathrm{softmax}(\mathbf{S})\, \boldsymbol{\Pi}^\top$.
Multiplying by the permuted values $\boldsymbol{\Pi}\mathbf{X}\mathbf{W}_v$
and using $\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}$ yields
$\boldsymbol{\Pi} f(\mathbf{X})$. Concatenating heads and applying
$\mathbf{W}_o$ row-wise preserves equivariance. $\blacksquare$

We verify permutation equivariance numerically on a four-head
`MultiHeadAttention` layer:

```python
attention = d2l.MultiHeadAttention(num_hiddens=64, num_heads=4)
X = torch.randn(1, 8, 64)
perm = torch.randperm(8)
Y = attention(X, X, X)
Y_perm = attention(X[:, perm], X[:, perm], X[:, perm])
print(f'max |Y[perm] - Y_perm|: {(Y[:, perm] - Y_perm).abs().max():.2e}')
```

Stacking equivariant layers or token-wise MLPs preserves equivariance. Note,
however, that a *causal mask* breaks permutation symmetry because position
$i$ attends over $i+1$ predecessors—an asymmetry exploited by *NoPE* below.

## Absolute Position Embeddings

The original Transformer ([Vaswani et al. 2017](../references.md#bib-Vaswani-Shazeer-Parmar-ea-2017)) breaks
permutation symmetry at the input by adding a position vector $\mathbf{p}_i
\in \mathbb{R}^d$ (row $i$ of $\mathbf{P}$) to each token embedding
$\mathbf{x}_i$: shuffling tokens maps $\mathbf{X} + \mathbf{P}$ to
$\boldsymbol{\Pi}\mathbf{X} + \mathbf{P} \neq
\boldsymbol{\Pi}(\mathbf{X} + \mathbf{P})$.

### Learned Positions

Models such as BERT ([Devlin et al. 2018](../references.md#bib-Devlin-Chang-Lee-ea-2018)) and GPT-2
([Radford et al. 2019](../references.md#bib-Radford-Wu-Child-ea-2019)) treat $\mathbf{P} \in \mathbb{R}^{L_{\max}
\times d}$ as a trainable embedding table with one parameter row per position
up to a fixed maximum length $L_{\max}$. Because rows beyond the training
context length never receive gradients, a learned table cannot extrapolate to
unseen positions.

<a id="subsec_pos-sinusoidal"></a>

### Sinusoidal Encodings

To define position vectors for arbitrary lengths without learned parameters,
[Vaswani et al. (2017)](../references.md#bib-Vaswani-Shazeer-Parmar-ea-2017) populate row $i$ of $\mathbf{P}$ with
sines and cosines at $d/2$ geometrically spaced frequencies $\omega_m =
10000^{-2m/d}$:

<a id="eq_sinusoidal-def"></a>

$$
p_{i, 2m} = \sin\left(\frac{i}{10000^{2m/d}}\right), \qquad p_{i, 2m+1} = \cos\left(\frac{i}{10000^{2m/d}}\right).
$$

As $\omega_m$ decreases from $1$ radian per token ($m = 0$) toward $10^{-4}$
($m = d/2 - 1$), the column pairs act as a continuous analog of a binary
counter: low-index columns oscillate rapidly to separate neighboring
positions, while high-index columns vary slowly across broad regions.

```python
def sinusoidal_encoding(max_len, num_hiddens):  #@save
    """The (max_len, num_hiddens) table of sinusoidal position codes."""
    theta = torch.arange(max_len)[:, None] / 10000 ** (
        torch.arange(0, num_hiddens, 2) / num_hiddens)
    return torch.stack([torch.sin(theta), torch.cos(theta)],
                       -1).reshape(max_len, num_hiddens)

P = sinusoidal_encoding(60, 32)
d2l.plot(torch.arange(60), P[:, 6:10].T, xlabel='position',
         figsize=(6, 2.5), legend=[f'column {d}' for d in range(6, 10)])
```

Displaying the full $60 \times 32$ encoding matrix `P` as a heatmap shows how rapidly oscillating high-frequency pairs on the left transition to slowly varying low-frequency pairs on the right, much like the binary digits of an integer counter:

```python
d2l.show_heatmaps(P[None, None], xlabel='column (encoding dimension)',
                  ylabel='row (position)', figsize=(3.5, 4), cmap='Blues')
```

### Sinusoidal Encodings as Rotations

By the trigonometric angle-addition identities, shifting position $i$ by an
offset $\delta$ applies a $2 \times 2$ rotation depending only on $\delta$ to
each frequency pair $(2m, 2m+1)$:

<a id="eq_sinusoidal-rotation"></a>

$$
\begin{bmatrix} \cos(\delta \omega_m) & \sin(\delta \omega_m) \\ -\sin(\delta \omega_m) & \cos(\delta \omega_m) \end{bmatrix}
\begin{bmatrix} p_{i, 2m} \\ p_{i, 2m+1} \end{bmatrix}
= \begin{bmatrix} \sin\left((i+\delta) \omega_m\right) \\ \cos\left((i+\delta) \omega_m\right) \end{bmatrix}
= \begin{bmatrix} p_{i+\delta, 2m} \\ p_{i+\delta, 2m+1} \end{bmatrix}.
$$

However, because $\mathbf{p}_i$ is *added* to $\mathbf{x}_i$, the bilinear
attention score with $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top /
\sqrt{d_h}$ expands into four terms:

<a id="eq_pos-four-terms"></a>

$$
\begin{aligned}
(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\, (\mathbf{x}_j + \mathbf{p}_j)
&= \underbrace{\mathbf{x}_i^\top \mathbf{A}\, \mathbf{x}_j}_{\textrm{content--content}}
+ \underbrace{\mathbf{x}_i^\top \mathbf{A}\, \mathbf{p}_j}_{\textrm{content--position}} \\
&\quad + \underbrace{\mathbf{p}_i^\top \mathbf{A}\, \mathbf{x}_j}_{\textrm{position--content}}
+ \underbrace{\mathbf{p}_i^\top \mathbf{A}\, \mathbf{p}_j}_{\textrm{position--position}}.
\end{aligned}
$$

The two cross terms couple content with *absolute* position (varying when $i$
and $j$ shift together), and even $\mathbf{p}_i^\top \mathbf{A}\,
\mathbf{p}_j$ depends purely on $j - i$ only if $\mathbf{A}$ is block-diagonal
with $2 \times 2$ scaled-rotation blocks (Exercise
[Exercise](#ex_positional-information-additive-codes)).

<a id="subsec_pos-rope"></a>

## Rotary Position Embeddings

*Rotary position embeddings* (RoPE) ([Su et al. 2024](../references.md#bib-Su-Lu-Pan-ea-2021)) apply position
transformations *multiplicatively* to queries and keys so that every score
depends only on the relative offset $j - i$:

<a id="eq_rope-goal"></a>

$$
(\mathbf{R}_i \mathbf{q})^\top (\mathbf{R}_j \mathbf{k}) = \mathbf{q}^\top \mathbf{R}_i^\top \mathbf{R}_j \mathbf{k} = \mathbf{q}^\top \mathbf{R}_{j-i} \mathbf{k} \quad \textrm{for all } i, j.
$$

Requiring $\mathbf{R}_i^\top \mathbf{R}_j = \mathbf{R}_{j-i}$ with full-rank
$\mathbf{R}_0$ implies: (1) $\mathbf{R}_0 = \mathbf{I}$ (from $\mathbf{R}_0^\top
\mathbf{R}_0 = \mathbf{R}_0$); (2) $\mathbf{R}_i^\top \mathbf{R}_i =
\mathbf{I}$, so every $\mathbf{R}_i$ is orthogonal and norm-preserving; and
(3) $\mathbf{R}_{i+j} = \mathbf{R}_i \mathbf{R}_j$, so $\mathbf{R}_i =
\mathbf{R}_1^i$. In an appropriate orthonormal basis (absorbable into
$\mathbf{W}_q, \mathbf{W}_k$), any orthogonal matrix $\mathbf{R}_1$ decomposes
into $2 \times 2$ planar rotations. RoPE partitions the $d_h$ coordinates of
each query and key into $d_h/2$ pairs and rotates pair $m$ at position $i$ by
$i\omega_m$ with $\omega_m = 10000^{-2m/d_h}$ ([Figure](#fig_rope-rotation)):

<a id="eq_rope-def"></a>

$$
\begin{aligned}
\mathbf{R}_i &= \begin{bmatrix} R(i\omega_0) & & \\ & \ddots & \\ & & R(i\omega_{d_h/2-1}) \end{bmatrix}, \\
R(\alpha) &= \begin{bmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{bmatrix}.
\end{aligned}
$$

Values are not rotated, ensuring that the layer's output remains invariant to
global position shifts. RoPE is the standard positional encoding in modern
open-weights language models.

<a id="fig_rope-rotation"></a>

![Rotary embeddings rotate each two-dimensional feature pair of the query and the key by an angle proportional to position. Shifting both positions by the same amount, here by 3, rotates both vectors together and leaves the angle between them ($2\theta + \varphi$ in both panels), and hence the attention score, unchanged. Here $\theta = \omega_m$ is the angle by which pair $m$ turns per position, and $\varphi$ is the angle between the unrotated query and key.](../../../assets/en/img/mdl-attention-rope-rotation.svg)

**Figure.** Rotary embeddings rotate each two-dimensional feature pair of the query and the key by an angle proportional to position. Shifting both positions by the same amount, here by 3, rotates both vectors together and leaves the angle between them ($2\theta + \varphi$ in both panels), and hence the attention score, unchanged. Here $\theta = \omega_m$ is the angle by which pair $m$ turns per position, and $\varphi$ is the angle between the unrotated query and key.

```python
def rope_tables(n, d, offset=0, base=10000.0, scale=None,  #@save
                device=None):
    """Cosines and sines, each (n, d/2), of the angles of the positions
    offset, ..., offset + n - 1."""
    pos = torch.arange(n, dtype=torch.float32, device=device) + offset
    omega = base ** (-torch.arange(0, d, 2, device=device) / d)
    if scale is not None:  # One angle factor per pair, shape (d/2,)
        omega = omega * scale
    theta = pos[:, None] * omega[None, :]
    return torch.cos(theta), torch.sin(theta)

def rope(x, offset=0, base=10000.0, scale=None, tables=None):  #@save
    """Rotate feature pairs of x (..., num_steps, d) by position angles;
    tables from rope_tables take the place of offset, base, and scale."""
    if tables is None:
        tables = rope_tables(*x.shape[-2:], offset, base, scale, x.device)
    # Angles in fp32, tables in the dtype of x: bf16 queries stay bf16
    cos, sin = (u.to(x.dtype) for u in tables)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin,
                        x1 * sin + x2 * cos], -1).flatten(-2)
```

Shifting all positions by an arbitrary offset leaves RoPE scores identical up
to float32 rounding, whereas additive sinusoidal scores change by $O(1)$ due
to the content--position cross terms of [Eq.](#eq_pos-four-terms):

```python
T, d = 32, 64
q, k = torch.randn(T, d), torch.randn(T, d)

scores = lambda off: rope(q, off) @ rope(k, off).T / math.sqrt(d)
for off in (1, 17, 480):
    print(f'RoPE, all positions shifted by {off:>3}: max score change '
          f'{(scores(off) - scores(0)).abs().max():.1e}')

P = sinusoidal_encoding(600, d)
added = lambda off: (q + P[off:off+T]) @ (k + P[off:off+T]).T / math.sqrt(d)
print(f'additive sinusoidal, shifted by  17: max score change '
      f'{(added(17) - added(0)).abs().max():.1e}')
```

## Distance Penalties and No Encoding

Two additional schemes leave token, query, and key vectors untouched:

* **ALiBi** (*Attention with Linear Biases*, ([Press et al. 2022](../references.md#bib-Press-Smith-Lewis-2022)))
  subtracts a linear distance penalty directly from the causal attention
  scores in head $h \in \{1, \ldots, H\}$:

  $$
  \mathrm{score}_{ij} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}} - m_h\,(i - j), \qquad m_h = 2^{-8h/H}.
  $$
  <a id="eq_alibi-def"></a>

  The geometric slopes $m_h$ (e.g., $1/4, 1/16, 1/64, 1/256$ for $H = 4$)
  equip different heads with different recency horizons and require no fixed
  table size.
* **NoPE** (*No Positional Encoding*,
  ([Kazemnejad et al. 2023](../references.md#bib-Kazemnejad-Padhi-Ramamurthy-ea-2023))) adds no positional signal at
  all, relying solely on the causal mask (which exposes $i + 1$ keys at
  position $i$) to break permutation symmetry.

## Extrapolation Beyond the Training Length

To compare how these five schemes perform in-distribution and when
extrapolating to longer contexts, we train at length $L = 128$ bytes and
evaluate perplexity at lengths $128$, $256$, and $512$.

<a id="subsec_tinycharlm"></a>

### The Language Model TinyCharLM

`TinyCharLM` embeds 256 byte values into width $d = 128$, applies two causal
self-attention blocks ($H = 4$ heads of width $d_h = 32$, with no MLP or
normalization layers so position enters exclusively through `pos`), and
projects back to byte logits via tied embedding weights
([Press and Wolf 2017](../references.md#bib-Press-Wolf-2017)).

```python
class TinyCharLM(nn.Module):  #@save
    """Attention-only language model."""
    def __init__(self, vocab_size, num_hiddens=128, num_heads=4, num_blks=2,
                 pos='rope', max_len=512, bias=False):
        super().__init__()
        assert pos in ('learned', 'sinusoidal', 'rope', 'alibi', 'none')
        self.num_heads, self.pos = num_heads, pos
        self.token_emb = nn.Embedding(vocab_size, num_hiddens)
        nn.init.normal_(self.token_emb.weight, std=0.02)
        if pos == 'learned':
            self.pos_emb = nn.Embedding(max_len, num_hiddens)
            nn.init.normal_(self.pos_emb.weight, std=0.02)
        if pos == 'sinusoidal':
            self.register_buffer('P', sinusoidal_encoding(max_len,
                                                          num_hiddens))
        if pos == 'rope':  # Base and per-pair angle factors of the rotation
            self.rope_base = 10000.0
            self.register_buffer('rope_scale',
                                 torch.ones(num_hiddens // num_heads // 2))
        self.blks = nn.ModuleList([nn.ModuleDict(dict(
            qkv=nn.Linear(num_hiddens, 3 * num_hiddens, bias=bias),
            proj=nn.Linear(num_hiddens, num_hiddens, bias=bias)))
            for _ in range(num_blks)])

    def stream(self, X, num_blks=None):
        """Residual stream after the first num_blks blocks (default: all),
        and the attention weights of those blocks."""
        H, maps = self.embed(X), []
        for blk in self.blks[:num_blks]:
            out, weights = self.attend(blk, H)
            H, maps = H + out, maps + [weights]
        return H, maps

    def forward(self, X):
        return F.linear(self.stream(X)[0], self.token_emb.weight)  # Tied

    def attention_weights(self, X):
        """Per-block attention maps, each (batch, num_heads, T, T)."""
        return self.stream(X)[1]
```

In `embed`, the sinusoidal table is scaled by $1/\sqrt{d}$ so its entries
match the scale of the $\mathcal{N}(0, 0.02^2)$ token embeddings without
altering the tied output logits:

```python
@d2l.add_to_class(TinyCharLM)  #@save
def embed(self, X):
    """Token embeddings plus the absolute position code, if any."""
    H = self.token_emb(X)
    if self.pos == 'learned':
        H = H + self.pos_emb(torch.arange(X.shape[1], device=X.device))
    if self.pos == 'sinusoidal':  # Table scaled to the token embeddings
        H = H + self.P[:X.shape[1]] / math.sqrt(H.shape[-1])
    return H
```

In `attend`, RoPE rotates queries and keys, whereas ALiBi adds the distance
bias $-m_h(i - j)$ to the pre-softmax scores:

```python
@d2l.add_to_class(TinyCharLM)  #@save
def alibi(self, T, device):
    """ALiBi bias -m_h (i - j) of every head, (num_heads, T, T)."""
    h = torch.arange(1, self.num_heads + 1, device=device)
    slopes = 2.0 ** (-8.0 * h / self.num_heads)
    pos = torch.arange(T, device=device, dtype=torch.float32)
    return slopes[:, None, None] * (pos[None, :] - pos[:, None])

@d2l.add_to_class(TinyCharLM)  #@save
def attend(self, blk, H):
    """Output of attention block blk on the stream H, and its weights."""
    B, T, D = H.shape
    q, k, v = blk['qkv'](H).chunk(3, -1)
    q, k, v = (u.reshape(B, T, self.num_heads, -1).transpose(1, 2)
               for u in (q, k, v))
    if self.pos == 'rope':
        q = rope(q, base=self.rope_base, scale=self.rope_scale)
        k = rope(k, base=self.rope_base, scale=self.rope_scale)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if self.pos == 'alibi':
        scores = scores + self.alibi(T, H.device)
    weights = d2l.masked_softmax(scores, d2l.causal_mask(T, device=H.device))
    out = (weights @ v).transpose(1, 2).reshape(B, T, D)
    return blk['proj'](out), weights
```

<a id="subsec_pos-experiment"></a>

### The Experiment

We train three seeds of each scheme for $3{,}000$ AdamW steps on 128-byte
windows of `d2l.WikiText103` ([subsec_tinylm](../chapter_optimization/test-models.md#subsec_tinylm)).

```python
data = d2l.WikiText103(batch_size=64, num_steps=128)
schemes = ('learned', 'sinusoidal', 'rope', 'alibi', 'none')

def train_tiny(**kwargs):
    """A TinyCharLM after 3000 steps, and its final training loss."""
    model = TinyCharLM(len(data.vocab), **kwargs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3,
                                  weight_decay=0.0)
    return model, d2l.final_loss(d2l.train_steps(model, data, optimizer,
                                                 3000))

runs = {}  # Three independently initialized models per scheme
for pos in schemes:
    trained = [train_tiny(pos=pos) for _ in range(3)]
    runs[pos] = [model for model, _ in trained]
    print(f'{pos:>10}: final training loss '
          + ', '.join(f'{loss:.2f}' for _, loss in trained))
models = {pos: ms[0] for pos, ms in runs.items()}  # The first run of each
```

We evaluate validation perplexity on identical validation bytes regrouped
into windows of $n \in \{128, 256, 512\}$, alongside a closed-form byte-bigram
baseline.

```python
train_len, batch = data.num_steps, 16
contexts = (train_len, 2 * train_len, 4 * train_len)
block = batch * max(contexts)  # Whole minibatches at every context
num_bytes = (len(data.val) - 1) // block * block
X, Y = data.windows(data.val, range(0, num_bytes, train_len))
eval_sets = {}
for n in contexts:  # The same bytes, regrouped into windows of n
    Xn, Yn = X.reshape(-1, n), Y.reshape(-1, n)
    eval_sets[n] = [(Xn[i:i + batch], Yn[i:i + batch])
                    for i in range(0, len(Xn), batch)]

def perplexities(model):
    return [d2l.lm_perplexity(model, eval_sets[n]) for n in contexts]

def mean_range(values):
    """Mean and (min-max) of the runs, one column of the table."""
    return f'{np.mean(values):5.1f} ({min(values):.1f}-{max(values):.1f})'

ppls = {pos: [perplexities(model) for model in ms] for pos, ms in runs.items()}
print(f'{num_bytes:,} validation bytes, mean (min-max) of three runs')
print(f'{"context":>10}: ' + ''.join(f'{n:>18}' for n in contexts))
for pos in schemes:  # zip(*...) turns runs x contexts into contexts x runs
    print(f'{pos:>10}: '
          + ''.join(f'{mean_range(col):>18}' for col in zip(*ppls[pos])))
```

To anchor these numbers, we compute the exact byte-level bigram perplexity on the same validation windows from Laplace-smoothed empirical transition counts over the training corpus:

```python
V = len(data.vocab)
counts = np.ones((V, V))  # Byte pair counts, plus one for unseen pairs
for s in range(0, len(data.train) - 1, 10**7):  # Chunks of 10^7 bytes
    a = data.train[s:s + 10**7 + 1].astype(np.int64)
    counts += np.bincount(a[:-1] * V + a[1:], minlength=V * V).reshape(V, V)
bigram = counts / counts.sum(1, keepdims=True)  # P(next byte | this byte)
x, y = np.asarray(X).reshape(-1), np.asarray(Y).reshape(-1)
print(f'byte bigram: perplexity {np.exp(-np.log(bigram[x, y]).mean()):.1f}')
```

At the training length ($n = 128$), RoPE achieves the lowest perplexity
($7.3$), ahead of learned ($9.6$), sinusoidal ($9.7$--$9.8$), and ALiBi ($9.9$--$10.0$), all
of which improve on the byte-bigram baseline ($11.6$); NoPE remains at the
bigram level in this small two-block model.

At $n = 512$, the three schemes whose representations encounter out-of-range
values degrade sharply: learned embeddings hit untrained rows ($128$--$511$),
sinusoidal slow columns take unseen values, and RoPE's low-frequency pairs
rotate to angles never seen during training. ALiBi's perplexity remains flat
at $9.9$. To see why, we measure the fraction of attention weight that ALiBi's
four heads place on keys at distance $\ge 128$, and compare against
masking out all keys at distance $\ge 128$:

```python
alibi_model, T = models['alibi'], max(contexts)
device = next(alibi_model.parameters()).device
X_eval = eval_sets[T][0][0].to(device)  # 16 windows of 512 bytes
i = torch.arange(T, device=device)
far = i[:, None] - i[None, :] >= train_len  # Offsets never trained on

def far_weight(weights):
    """Per head: mean weight on far keys, over queries from train_len on."""
    return (weights * far).sum(-1)[..., train_len:].mean((0, -1)).tolist()

with torch.inference_mode():
    maps = alibi_model.attention_weights(X_eval)
    bias_only = d2l.masked_softmax(alibi_model.alibi(T, device)[None],
                                   d2l.causal_mask(T, device=device))
print(f'{"head":>10}: ' + ''.join(f'{h:>9}' for h in range(1, 5)))
for name, weights in [('bias alone', bias_only)] + [
        (f'block {b}', w) for b, w in enumerate(maps, 1)]:
    print(f'{name:>10}: ' + ''.join(f'{w:9.3f}' for w in far_weight(weights)))
```

We confirm this directly with `WindowedALiBi`, which copies the trained ALiBi weights and hard-masks all keys at distance $\ge 128$ (`window=train_len`) when evaluating at length $T = 512$:

```python
class WindowedALiBi(TinyCharLM):
    """ALiBi whose queries see only the window most recent keys."""
    def __init__(self, *args, window, **kwargs):
        super().__init__(*args, **kwargs)
        self.window = window

    def alibi(self, T, device):
        i = torch.arange(T, device=device)
        return super().alibi(T, device).masked_fill(
            i[:, None] - i[None, :] >= self.window, -math.inf)

full, windowed = [], []
for model in runs['alibi']:
    model_w = WindowedALiBi(len(data.vocab), pos='alibi',
                            window=train_len).to(device)
    model_w.load_state_dict(model.state_dict())  # Same trained weights
    full.append(d2l.lm_perplexity(model, eval_sets[T]))
    windowed.append(d2l.lm_perplexity(model_w, eval_sets[T]))
for name, ppl in ('all keys', full), (f'keys < {train_len} back', windowed):
    print(f'{name:>16}: perplexity at {T} {mean_range(ppl)}')
```

Removing all keys at distance $\ge 128$ leaves ALiBi's perplexity unchanged:
its steep heads already ignore distant keys, and its gentle heads compute a
broad recency-weighted average that gains nothing from bytes beyond 128. Thus
a flat extrapolation curve indicates that a scheme avoids breaking on distant
keys, not necessarily that it extracts long-range information from them.

<a id="subsec_pos-context-extension"></a>

### Extending a Trained Model's Context

Why does RoPE break beyond the training length $L = 128$, and how can we
repair it? For head width $d_h = 32$, the $16$ coordinate pairs have periods
$2\pi / \omega_m = 2\pi \cdot 10000^{m/16}$. The first $6$ *fast* pairs have
periods $\le 112 < 128$ and already complete full rotations within the
training window; the remaining $10$ *slow* pairs have periods from $199$ to
$35{,}000$ and rotate into unseen angular regions at $n = 512$.

*Position interpolation* ([Chen et al. 2023](../references.md#bib-Chen-Wong-Chen-ea-2023)) scales all angles by
$128 / 512 = 1/4$ to map the new context range back into the trained interval
$[0, 128)$. However, scaling the fast pairs without fine-tuning destroys the
local phase differences used to distinguish neighboring bytes. Leaving the
fast pairs untouched and scaling *only* the slow pairs—the core idea behind
*YaRN* ([Peng et al. 2024](../references.md#bib-Peng-Quesnelle-Fan-ea-2024)) and *NTK-aware scaling* (which
increases the base $b \mapsto b\, s^{d_h/(d_h - 2)}$)—recovers most of the
extrapolation perplexity at zero training cost:

```python
rope_model = models['rope']
d_head = 2 * rope_model.rope_scale.numel()
periods = (2 * math.pi
           * rope_model.rope_base ** (torch.arange(0, d_head, 2) / d_head))
slow = periods > train_len
print(f'{int(slow.sum())} of {d_head // 2} pairs have periods above '
      f'{train_len}')
ones = torch.ones(d_head // 2)
shrink = train_len / max(contexts)  # Longest context into the trained one
factors = {'unscaled': ones, 'all pairs': ones * shrink,
           'slow pairs': torch.where(slow, ones * shrink, ones)}
print(f'{"context":>10}: ' + ''.join(f'{n:>18}' for n in contexts))
for name, factor in factors.items():  # Each of the three trained RoPE runs
    ppl = []
    for rope_model in runs['rope']:
        rope_model.rope_scale.copy_(factor)
        ppl.append(perplexities(rope_model))
        rope_model.rope_scale.copy_(ones)
    print(f'{name:>10}: ' + ''.join(f'{mean_range(col):>18}'
                                    for col in zip(*ppl)))
```

Rescaling only the slow pairs cuts length-512 perplexity from about $27$ down to
about $9$ without updating a single weight, and a brief fine-tune at the target
length eliminates the remaining gap (Exercise
[Exercise](#ex_positional-information-position-interpolation)).

## Summary

Unmasked self-attention is permutation equivariant, satisfying $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$ for every token permutation $\boldsymbol{\Pi}$. Additive position embeddings (learned or sinusoidal) break this symmetry at the input, but introduce content–position cross terms tied to absolute indices and degrade beyond the training length. Requiring attention scores to depend solely on the relative offset $j - i$ forces orthogonal planar rotations on queries and keys (*RoPE*), whereas *ALiBi* subtracts a per-head linear distance penalty $-m_h(i - j)$. Beyond the training window, RoPE degrades specifically in low-frequency coordinate pairs whose wavelengths exceed the training length, and selectively interpolating those slow pairs while leaving high-frequency pairs intact restores long-context performance.

## Exercises

1. **Distinct positions, distinct codes.** Let $\mathbf{p}_i$ be row $i$ of
   the sinusoidal table [Eq.](#eq_sinusoidal-def) of width $d$, with the
   frequencies $\omega_m = 1/10000^{2m/d}$.
    1. Show that
       $$\mathbf{p}_i^\top \mathbf{p}_{i+\delta} = \sum_{m=0}^{d/2-1} \cos(\delta\,\omega_m),$$
       derive $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|^2$ from it, and
       conclude that both quantities depend on the offset $\delta$ alone.
    1. Conclude that $\mathbf{p}_i = \mathbf{p}_{i'}$ only if
       $(i - i')\,\omega_m$ is a multiple of $2\pi$ for every $m$, and that
       no two distinct integer positions share a row, whatever the value of
       `max_len`.
    1. The fastest pair has period $2\pi$, so it nearly repeats at integer
       offsets close to multiples of $2\pi$. Find the offset $\delta < 512$
       at which its angle comes closest to a multiple of $2\pi$, and give
       the residual angle. For $d = 32$, compare
       $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|$ at this offset with its
       value at $\delta = 1$, say which pairs keep the two positions of the
       near repeat apart, and relate the answer to the binary counting
       of [subsec_pos-sinusoidal](#subsec_pos-sinusoidal).
   <a id="ex_positional-information-distinct-positions-distinct-codes"></a>

1. **Additive codes in the score.** With the additive encoding of
   [subsec_pos-sinusoidal](#subsec_pos-sinusoidal), a first-layer head scores the inputs at
   positions $i$ and $j$ by the four terms of [Eq.](#eq_pos-four-terms),
   with $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$.
    1. Let $\mathbf{J}$ be the rotation of the plane by $\pi/2$. Using
       [Eq.](#eq_sinusoidal-rotation), show that the position--position
       term $\mathbf{p}_i^\top \mathbf{A}\, \mathbf{p}_j$ depends only on
       $j - i$ when $\mathbf{A}$ is block diagonal with $2 \times 2$ blocks
       $a_m \mathbf{I} + b_m \mathbf{J}$, one per frequency pair. Exercise [Exercise](#ex_positional-information-distinct-positions-distinct-codes)
       treats $\mathbf{A} = \mathbf{I}$. Then show that a single nonzero
       entry of $\mathbf{A}$ that couples two different frequency pairs
       destroys this property.
    1. Determine when the content--position term
       $\mathbf{x}_i^\top \mathbf{A}\, \mathbf{p}_j$ is unchanged for every
       shift of $j$. Use the answer to explain the score change of the
       additive encoding in the shift test of [subsec_pos-rope](#subsec_pos-rope),
       and why RoPE has no content--position term.
   <a id="ex_positional-information-additive-codes"></a>

1. [code] **Where extrapolation fails.** The perplexities of
   [subsec_pos-experiment](#subsec_pos-experiment) at context 512 average the loss over all
   positions of each sequence.
    1. Check numerically that in each of the five models the logits at
       positions 0 to 127 of a length-512 sequence agree, up to
       floating-point round-off, with those computed from its first 128
       tokens alone. Which two properties of `TinyCharLM` guarantee this
       for every scheme?
    1. Compute the validation loss at every position of the length-512
       sequences for the five models, average it over windows of 16
       positions, and plot it against position. For each scheme, where does
       the curve leave the level it holds below position 128, and does the
       loss jump at position 128 or grow gradually?
    1. Restrict every query of `models['rope']` to the 128 most recent
       keys, itself included, by adding a band constraint to the causal
       mask in a subclass that overrides `attend`, copy the trained
       weights into it, and repeat the measurement. Compare the windowed
       curve beyond position 128 with the unwindowed curve below it. Do
       offsets beyond 127 account for the degradation of RoPE at context
       512?
   <a id="ex_positional-information-where-extrapolation-fails"></a>

1. **Biases that keep the symmetry.** ● Suppose that a fixed matrix
   $\mathbf{B} \in \mathbb{R}^{n \times n}$ is added to the score matrix
   $\mathbf{S}$ of the proof before the softmax, so that the self-attention
   layer ([sec_multihead-attention](multihead-attention.md#sec_multihead-attention)) computes
   $\mathrm{softmax}(\mathbf{S} + \mathbf{B})\, \mathbf{X}\mathbf{W}_v$.
    1. Show that the proposition still holds for every permutation matrix
       $\boldsymbol{\Pi}$ with $\boldsymbol{\Pi}^\top \mathbf{B}
       \boldsymbol{\Pi} = \mathbf{B}$.
    1. Find all matrices $\mathbf{B}$ that satisfy this condition for every
       permutation, and describe how each of them changes the attention
       weights.
    1. Without the causal mask, the ALiBi bias of [Eq.](#eq_alibi-def)
       extends symmetrically to $B_{ij} = -m_h\,|i - j|$. Determine the
       permutations that preserve this matrix, and state what the result
       implies for an unmasked layer that receives this bias and no other
       positional signal. Explain why the causal ALiBi of
       [Eq.](#eq_alibi-def) does not share this symmetry.

1. **Offset preference in RoPE.** ● Split a query $\mathbf{q}$ and a key
   $\mathbf{k}$ into the $d_h/2$ two-dimensional pairs $\mathbf{q}^{(m)},
   \mathbf{k}^{(m)} \in \mathbb{R}^2$ on which [Eq.](#eq_rope-def) acts,
   and let $\delta = j - i$ be the offset of the key position $j$ from the
   query position $i$.
    1. Show that the RoPE score [Eq.](#eq_rope-goal) equals
       $$\sum_{m=0}^{d_h/2-1} \|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\| \cos(\delta\,\omega_m - \psi_m),$$
       where $\psi_m$ is the angle from $\mathbf{k}^{(m)}$ to
       $\mathbf{q}^{(m)}$ (the $\varphi$ of [Figure](#fig_rope-rotation)
       with the opposite sign).
    1. Choose the angles $\psi_m$ so that every pair contributes its
       maximum at the offset $\delta = -1$, the previous token. With all
       products $\|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\|$ equal to $c$,
       show that the score, as a function of $\delta$, is $c$ times a
       shifted copy of the dot product $\mathbf{p}_i^\top
       \mathbf{p}_{i+\delta}$ of Exercise [Exercise](#ex_positional-information-distinct-positions-distinct-codes) for a sinusoidal table of width
       $d_h$.
    1. Take $d_h = 32$ and the query at position 127, which attends to the
       offsets $\delta = -127, \ldots, 0$. Let the attention logits equal
       these scores, with the factor $1/\sqrt{d_h}$ absorbed into $c$. Find
       the $c$ at which the offset $-1$ receives half of the softmax
       weight, and identify the offsets that compete most with it. Which
       pairs set the gap between the score at $-1$ and the scores at its
       neighbors?
   <a id="ex_positional-information-offset-preference-rope"></a>

1. [extended] **Position interpolation.** ● The last cell of
   [subsec_pos-context-extension](#subsec_pos-context-extension) rescales the angles of the
   trained RoPE models without any training. This problem explains its
   result, adds the base change of NTK-aware scaling, and completes the
   recipe with a fine-tune.
    1. Show that a pair that completes a full rotation within the training
       offsets 0 to 127 has already met, to within $\omega_m/2$ modulo
       $2\pi$, every angle that a longer offset produces. Compute the gap
       of Exercise [Exercise](#ex_positional-information-offset-preference-rope)
       between the score at offset $-1$ and the scores at its neighbors for
       $d_h = 32$, before the rescaling, after the uniform rescaling by
       $128/512$, and after the rescaling of only the pairs whose period
       exceeds 128 positions. Relate the result to the perplexities at
       context 128 in the cell.
    1. Show that the base $b' = b\, s^{d_h/(d_h-2)}$ leaves $\omega_0$
       unchanged and divides $\omega_{d_h/2-1}$ by $s$. Set `rope_base` of
       `models['rope']` to this base for $s = 4$, evaluate at 128, 256,
       and 512 without training, and compare with the two rescalings of
       the cell.
    1. Fine-tune for a few hundred steps at context 512, on
       `d2l.WikiText103(batch_size=16, num_steps=512)`, with each of the two
       rescalings of the cell, each starting from a copy of the trained
       `models['rope']`. Re-evaluate at 128, 256, and 512, and compare with
       the unscaled model and with the ALiBi model of the experiment in
       [subsec_pos-experiment](#subsec_pos-experiment) at the same lengths.
   <a id="ex_positional-information-position-interpolation"></a>

[Discussions](https://d2l.discourse.group/t/36771)
