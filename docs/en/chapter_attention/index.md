<a id="chap_attention"></a>

# Attention

The recurrent models of [chap_rnn](../chapter_recurrent-neural-networks/index.md#chap_rnn) read a sequence one token at a
time and compress everything they have seen into a hidden state of fixed
size. If a prediction near the end of a long document depends on a detail
from the first paragraph, the recurrent network must have written that detail
into its hidden state long before knowing it would be needed. Rather than
compressing history into a single vector, can a network retain a
representation at every position and retrieve only what the current
prediction requires?

*Attention* does exactly this. At each lookup, a *query* vector representing
what the current position seeks is scored against a *key* vector at every
candidate position. A softmax converts those scores into nonnegative weights
that sum to one, and the layer returns the weighted average of the *value*
vectors stored at those positions. Because a weighted average is smooth,
gradient descent can train the projections that produce queries, keys, and
values end to end. Running several such lookups in parallel gives *multi-head
attention*. Introduced for neural machine translation so a decoder could
consult every source word directly ([Bahdanau et al. 2015](../references.md#bib-Bahdanau-Cho-Bengio-2014)),
attention became the sole position-mixing operation in the Transformer
([Vaswani et al. 2017](../references.md#bib-Vaswani-Shazeer-Parmar-ea-2017)).

Replacing recurrence with all-pairs lookup introduces three new challenges:

1. **Order blindness:** A weighted sum is invariant to permutations of its
   inputs, so positional information must be injected explicitly.
2. **Quadratic scaling:** Scoring all pairs of $n$ tokens requires $O(n^2)$
   operations and memory, motivating both IO-aware exact kernels and sub-quadratic
   approximations.
3. **Mechanistic interpretation:** Attention weights show *where* a head
   reads, not *what* function it computes across layers.

The first three sections construct the layer: differentiable key--value
lookup ([sec_queries-keys-values](queries-keys-values.md#sec_queries-keys-values)), scaled dot-product scoring and
boolean masking ([sec_attention-scoring-functions](attention-scoring.md#sec_attention-scoring-functions)), and multi-head
self-attention ([sec_multihead-attention](multihead-attention.md#sec_multihead-attention)).
[sec_positional-information](positional-information.md#sec_positional-information) addresses sequence order through
absolute, rotary (RoPE), and relative (ALiBi) positional encodings. The next
two sections address computational scale: [sec_attention-at-scale](attention-at-scale.md#sec_attention-at-scale)
derives tiled online-softmax kernels (FlashAttention) that avoid
materializing the $n \times n$ score matrix, and
[sec_windowed-linear-attention](windowed-linear-attention.md#sec_windowed-linear-attention) examines sliding-window and linear
attention variants. Finally, [sec_what-attention-computes](what-attention-computes.md#sec_what-attention-computes) analyzes
trained attention circuits through the residual stream, QK/OV decompositions,
and two-layer induction heads, and [sec_attention-further-reading](further-reading.md#sec_attention-further-reading)
surveys extensions and primary literature.

Readers heading directly to [chap_transformers](../chapter_transformers/index.md#chap_transformers) need only the first
four sections and the residual-stream formulation at the start of
[sec_what-attention-computes](what-attention-computes.md#sec_what-attention-computes); the sections on computational cost can
be read alongside [sec_kv-cache](../chapter_transformers/kv-cache.md#sec_kv-cache) and [chap_modern_rnn](../chapter_recurrent-modern/index.md#chap_modern_rnn).
