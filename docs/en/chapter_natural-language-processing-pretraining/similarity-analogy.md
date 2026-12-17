<a id="sec_synonyms"></a>

# Word Similarity and Analogy

In [sec_word2vec_pretraining](word2vec-pretraining.md#sec_word2vec_pretraining), 
we trained a word2vec model on a small dataset, 
and applied it
to find semantically similar words 
for an input word.
In practice,
word vectors that are pretrained
on large corpora can be
applied to downstream
natural language processing tasks,
which will be covered later
in [chap_nlp_app](../chapter_natural-language-processing-applications/index.md#chap_nlp_app).
To demonstrate 
semantics of pretrained word vectors
from large corpora in a straightforward way,
let's apply them
in the word similarity and analogy tasks.

```python
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```python
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```python
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```python
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```python
import os
```

## Loading Pretrained Word Vectors

Below lists pretrained GloVe embeddings of dimension 50, 100, and 300,
which can be downloaded from the [GloVe website](https://nlp.stanford.edu/projects/glove/).
The pretrained fastText embeddings are available in multiple languages.
Here we consider one English version (300-dimensional "wiki.en") that can be downloaded from the
[fastText website](https://fasttext.cc/).

```python
#@save
d2l.DATA_HUB['glove.6b.50d'] = (d2l.DATA_URL + 'glove.6B.50d.zip',
                                '0b8703943ccdb6eb788e6f091b8946e82231bc4d')

#@save
d2l.DATA_HUB['glove.6b.100d'] = (d2l.DATA_URL + 'glove.6B.100d.zip',
                                 'cd43bfb07e44e6f27cbcc7bc9ae3d80284fdaf5a')

#@save
d2l.DATA_HUB['glove.42b.300d'] = (d2l.DATA_URL + 'glove.42B.300d.zip',
                                  'b5116e234e9eb9076672cfeabf5469f3eec904fa')

#@save
d2l.DATA_HUB['wiki.en'] = (d2l.DATA_URL + 'wiki.en.zip',
                           'c1816da3821ae9f43899be655002f6c723e91b88')
```

To load these pretrained GloVe and fastText embeddings, we define the following `TokenEmbedding` class.

```python
#@tab pytorch, mxnet, jax
#@save
class TokenEmbedding:
    """Token Embedding."""
    def __init__(self, embedding_name):
        self.idx_to_token, self.idx_to_vec = self._load_embedding(
            embedding_name)
        self.unknown_idx = 0
        self.token_to_idx = {token: idx for idx, token in
                             enumerate(self.idx_to_token)}

    def _load_embedding(self, embedding_name):
        idx_to_token, idx_to_vec = ['<unk>'], []
        data_dir = d2l.download_extract(embedding_name)
        # GloVe website: https://nlp.stanford.edu/projects/glove/
        # fastText website: https://fasttext.cc/
        with open(os.path.join(data_dir, 'vec.txt'), 'r') as f:
            for line in f:
                elems = line.rstrip().split(' ')
                token, elems = elems[0], [float(elem) for elem in elems[1:]]
                # Skip header information, such as the top row in fastText
                if len(elems) > 1:
                    idx_to_token.append(token)
                    idx_to_vec.append(elems)
        idx_to_vec = [[0] * len(idx_to_vec[0])] + idx_to_vec
        return idx_to_token, d2l.tensor(idx_to_vec)

    def __getitem__(self, tokens):
        indices = [self.token_to_idx.get(token, self.unknown_idx)
                   for token in tokens]
        vecs = self.idx_to_vec[d2l.tensor(indices)]
        return vecs

    def __len__(self):
        return len(self.idx_to_token)
```

```python
#@tab tensorflow
#@save
class TokenEmbedding:
    """Token Embedding."""
    def __init__(self, embedding_name):
        self.idx_to_token, self.idx_to_vec = self._load_embedding(
            embedding_name)
        self.unknown_idx = 0
        self.token_to_idx = {token: idx for idx, token in
                             enumerate(self.idx_to_token)}

    def _load_embedding(self, embedding_name):
        idx_to_token, idx_to_vec = ['<unk>'], []
        data_dir = d2l.download_extract(embedding_name)
        with open(os.path.join(data_dir, 'vec.txt'), 'r') as f:
            for line in f:
                elems = line.rstrip().split(' ')
                token, elems = elems[0], [float(elem) for elem in elems[1:]]
                if len(elems) > 1:
                    idx_to_token.append(token)
                    idx_to_vec.append(elems)
        idx_to_vec = [[0] * len(idx_to_vec[0])] + idx_to_vec
        return idx_to_token, tf.constant(idx_to_vec, dtype=tf.float32)

    def __getitem__(self, tokens):
        indices = [self.token_to_idx.get(token, self.unknown_idx)
                   for token in tokens]
        return tf.gather(self.idx_to_vec, indices)

    def __len__(self):
        return len(self.idx_to_token)
```

Below we load the
50-dimensional GloVe embeddings
(pretrained on a Wikipedia subset).
When creating the `TokenEmbedding` instance,
the specified embedding file has to be downloaded if it
was not yet.

```python
glove_6b50d = TokenEmbedding('glove.6b.50d')
```

Output the vocabulary size. The vocabulary contains 400000 words (tokens) and a special unknown token.

```python
len(glove_6b50d)
```

We can get the index of a word in the vocabulary, and vice versa.

```python
glove_6b50d.token_to_idx['beautiful'], glove_6b50d.idx_to_token[3367]
```

## Applying Pretrained Word Vectors

Using the loaded GloVe vectors,
we will demonstrate their semantics
by applying them
in the following word similarity and analogy tasks.

### Word Similarity

Similar to [subsec_apply-word-embed](word2vec-pretraining.md#subsec_apply-word-embed),
in order to find semantically similar words
for an input word
based on cosine similarities between
word vectors,
we implement the following `knn`
($k$-nearest neighbors) function.

```python
#@tab mxnet
def knn(W, x, k):
    # Add 1e-9 for numerical stability
    cos = mnp.dot(W, x.reshape(-1,)) / (
        mnp.sqrt(mnp.sum(W * W, axis=1) + 1e-9) * mnp.sqrt((x * x).sum()))
    topk = npx.topk(cos, k=k, ret_typ='indices')
    return topk, [cos[int(i)] for i in topk]
```

```python
#@tab pytorch
def knn(W, x, k):
    # Add 1e-9 for numerical stability
    cos = torch.mv(W, x.reshape(-1,)) / (
        torch.sqrt(torch.sum(W * W, axis=1) + 1e-9) *
        torch.sqrt((x * x).sum()))
    vals, topk = torch.topk(cos, k=k)
    return topk, vals
```

```python
#@tab jax
def knn(W, x, k):
    # Add 1e-9 for numerical stability
    cos = jnp.dot(W, x.reshape(-1,)) / (
        jnp.sqrt(jnp.sum(W * W, axis=1) + 1e-9) *
        jnp.sqrt((x * x).sum()))
    topk = jnp.argsort(-cos)[:k]
    return topk, [cos[int(i)] for i in topk]
```

```python
#@tab tensorflow
def knn(W, x, k):
    # Add 1e-9 for numerical stability
    cos = tf.linalg.matvec(W, tf.reshape(x, (-1,))) / (
        tf.sqrt(tf.reduce_sum(W * W, axis=1) + 1e-9) *
        tf.sqrt(tf.reduce_sum(x * x)))
    topk = tf.argsort(-cos)[:k]
    return topk, [cos[int(i)] for i in topk]
```

Then, we 
search for similar words
using the pretrained word vectors 
from the `TokenEmbedding` instance `embed`.

```python
def get_similar_tokens(query_token, k, embed):
    topk, cos = knn(embed.idx_to_vec, embed[[query_token]], k + 1)
    for i, c in zip(topk[1:], cos[1:]):  # Exclude the input word
        print(f'cosine sim={float(c):.3f}: {embed.idx_to_token[int(i)]}')
```

The vocabulary of the pretrained word vectors
in `glove_6b50d` contains 400000 words and a special unknown token. 
Excluding the input word and unknown token,
among this vocabulary
let's find 
three most semantically similar words
to word "chip".

```python
get_similar_tokens('chip', 3, glove_6b50d)
```

Below outputs similar words
to "baby" and "beautiful".

```python
get_similar_tokens('baby', 3, glove_6b50d)
```

```python
get_similar_tokens('beautiful', 3, glove_6b50d)
```

### Word Analogy

Besides finding similar words,
we can also apply word vectors
to word analogy tasks.
For example,
“man”:“woman”::“son”:“daughter”
is the form of a word analogy:
“man” is to “woman” as “son” is to “daughter”.
Specifically,
the word analogy completion task
can be defined as:
for a word analogy 
$a : b :: c : d$, given the first three words $a$, $b$ and $c$, find $d$. 
Denote the vector of word $w$ by $\textrm{vec}(w)$. 
To complete the analogy,
we will find the word 
whose vector is most similar
to the result of $\textrm{vec}(c)+\textrm{vec}(b)-\textrm{vec}(a)$.

```python
def get_analogy(token_a, token_b, token_c, embed):
    vecs = embed[[token_a, token_b, token_c]]
    x = vecs[1] - vecs[0] + vecs[2]
    topk, cos = knn(embed.idx_to_vec, x, 1)
    return embed.idx_to_token[int(topk[0])]  # Remove unknown words
```

Let's verify the "male-female" analogy using the loaded word vectors.

```python
get_analogy('man', 'woman', 'son', glove_6b50d)
```

Below completes a
“capital-country” analogy: 
“beijing”:“china”::“tokyo”:“japan”.
This demonstrates 
semantics in the pretrained word vectors.

```python
get_analogy('beijing', 'china', 'tokyo', glove_6b50d)
```

For the
“adjective-superlative adjective” analogy
such as 
“bad”:“worst”::“big”:“biggest”,
we can see that the pretrained word vectors
may capture the syntactic information.

```python
get_analogy('bad', 'worst', 'big', glove_6b50d)
```

To show the captured notion
of past tense in the pretrained word vectors,
we can test the syntax using the
"present tense-past tense" analogy: “do”:“did”::“go”:“went”.

```python
get_analogy('do', 'did', 'go', glove_6b50d)
```

## Summary

* In practice, word vectors that are pretrained on large corpora can be applied to downstream natural language processing tasks.
* Pretrained word vectors can be applied to the word similarity and analogy tasks.

## Exercises

1. Test the fastText results using `TokenEmbedding('wiki.en')`.
1. Write a variant of `knn` that ranks words by the dot product
   $\mathbf{W} \mathbf{x}$ instead of the cosine similarity. Run
   `get_similar_tokens` with both scores for "chip", "baby", and
   "beautiful", and report the five nearest words of each together with
   the norms of their vectors. Explain why the dot product prefers the
   words that it adds to the lists.
1. `get_analogy` returns the word whose vector is closest to
   $\mathbf{x} = \textrm{vec}(b) - \textrm{vec}(a) + \textrm{vec}(c)$ among
   all words, including $a$, $b$, and $c$.
    1. Complete the analogies "man":"king"::"woman":? and
       "good":"better"::"bad":? with `get_analogy` and `glove_6b50d`, and
       report the answers.
    1. Show that ranking words $d$ by the cosine similarity of
       $\textrm{vec}(d)$ and $\mathbf{x}$ is the same as ranking them by
       $\|\textrm{vec}(b)\| \cos(d, b) - \|\textrm{vec}(a)\| \cos(d, a) + \|\textrm{vec}(c)\| \cos(d, c)$,
       where $\cos(d, b)$ is the cosine similarity of $\textrm{vec}(d)$ and
       $\textrm{vec}(b)$. Use this to explain the answers of the previous
       part.
    1. Modify `get_analogy` to exclude $a$, $b$, $c$, and the unknown token
       from the candidates. Report its answers for the two analogies above
       and for the four analogies of this section.
1. Word vectors reproduce associations that are present in their training
   corpus. Using a version of `get_analogy` that excludes the query words
   from the candidates, report the five best candidates for
   "man":"doctor"::"woman":? and for "woman":"nurse"::"man":?. Find one more
   analogy in `glove_6b50d` that reproduces a social stereotype, for
   example about professions or nationalities. Explain how the
   co-occurrence counts $x_{ij}$ of [sec_glove](glove.md#sec_glove) produce such
   associations, and describe one way in which they can harm a downstream
   system that uses these vectors as input features.

   *Adapted from Stanford CS224N,
   [Assignment 1](https://web.stanford.edu/class/cs224n/assignments/a1_preview/exploring_word_vectors.html),
   Questions 2.7–2.9.*
1. When the vocabulary is extremely large, how can we find similar words or complete a word analogy faster?

[Discussions](https://d2l.discourse.group/t/1336)
