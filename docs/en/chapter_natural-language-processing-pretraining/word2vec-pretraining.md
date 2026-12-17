<a id="sec_word2vec_pretraining"></a>

# Pretraining word2vec

We go on to implement the skip-gram
model defined in
[sec_word2vec](word2vec.md#sec_word2vec).
Then
we will pretrain word2vec using negative sampling
on the PTB dataset.
First of all,
let's obtain the data iterator
and the vocabulary for this dataset
by calling the `d2l.load_data_ptb`
function, which was described in [sec_word2vec_data](word-embedding-dataset.md#sec_word2vec_data)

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
#@tab tensorflow
import keras
```

```python
batch_size, max_window_size, num_noise_words = 512, 5, 5
data_iter, vocab = d2l.load_data_ptb(batch_size, max_window_size,
                                     num_noise_words)
```

## The Skip-Gram Model

We implement the skip-gram model
by using embedding layers and batch matrix multiplications.
First, let's review
how embedding layers work.

### Embedding Layer

As described in [sec_seq2seq](../chapter_recurrent-modern/seq2seq.md#sec_seq2seq),
an embedding layer
maps a token's index to its feature vector.
The weight of this layer
is a matrix whose number of rows equals to
the dictionary size (`input_dim`) and
number of columns equals to
the vector dimension for each token (`output_dim`).
After a word embedding model is trained,
this weight is what we need.

```python
#@tab mxnet
embed = nn.Embedding(input_dim=20, output_dim=4)
embed.initialize()
embed.weight
```

```python
#@tab pytorch
embed = nn.Embedding(num_embeddings=20, embedding_dim=4)
print(f'Parameter embedding_weight ({embed.weight.shape}, '
      f'dtype={embed.weight.dtype})')
```

```python
#@tab jax
embed = nnx.Embed(num_embeddings=20, features=4, rngs=nnx.Rngs(0))
print(f'Parameter embedding ({embed.embedding.shape}, '
      f'dtype={embed.embedding.dtype})')
```

```python
#@tab tensorflow
embed = keras.layers.Embedding(input_dim=20, output_dim=4)
# Build the layer so weights are allocated
embed.build((None,))
print(f'Parameter embeddings ({embed.embeddings.shape}, '
      f'dtype={embed.embeddings.dtype})')
```

The input of an embedding layer is the
index of a token (word).
For any token index $i$,
its vector representation
can be obtained from
the $i^\textrm{th}$ row of the weight matrix
in the embedding layer.
Since the vector dimension (`output_dim`)
was set to 4,
the embedding layer
returns vectors with shape (2, 3, 4)
for a minibatch of token indices with shape
(2, 3).

```python
#@tab mxnet, pytorch
x = d2l.tensor([[1, 2, 3], [4, 5, 6]])
embed(x)
```

```python
#@tab jax
x = jnp.array([[1, 2, 3], [4, 5, 6]])
embed(x)
```

```python
#@tab tensorflow
x = tf.constant([[1, 2, 3], [4, 5, 6]])
embed(x)
```

### Defining the Forward Propagation

In the forward propagation,
the input of the skip-gram model
includes
the center word indices `center`
of shape (batch size, 1)
and
the concatenated context and noise word indices `contexts_and_negatives`
of shape (batch size, `max_len`),
where `max_len`
is defined
in [subsec_word2vec-minibatch-loading](word-embedding-dataset.md#subsec_word2vec-minibatch-loading).
These two variables are first transformed from the
token indices into vectors via the embedding layer,
then their batch matrix multiplication
returns
an output of shape (batch size, 1, `max_len`).
Each element in the output is the dot product of
a center word vector and a context or noise word vector.

```python
#@tab mxnet
def skip_gram(center, contexts_and_negatives, embed_v, embed_u):
    v = embed_v(center)
    u = embed_u(contexts_and_negatives)
    pred = npx.batch_dot(v, u.swapaxes(1, 2))
    return pred
```

```python
#@tab pytorch
def skip_gram(center, contexts_and_negatives, embed_v, embed_u):
    v = embed_v(center)
    u = embed_u(contexts_and_negatives)
    pred = torch.bmm(v, u.permute(0, 2, 1))
    return pred
```

```python
#@tab jax
def skip_gram(center, contexts_and_negatives, embed_v, embed_u):
    v = embed_v(center)
    u = embed_u(contexts_and_negatives)
    pred = jnp.matmul(v, jnp.transpose(u, (0, 2, 1)))
    return pred
```

```python
#@tab tensorflow
def skip_gram(center, contexts_and_negatives, embed_v, embed_u):
    v = embed_v(center)
    u = embed_u(contexts_and_negatives)
    pred = tf.linalg.matmul(v, tf.transpose(u, perm=[0, 2, 1]))
    return pred
```

Let's print the output shape of this `skip_gram` function for some example inputs.

```python
#@tab mxnet
skip_gram(mnp.ones((2, 1)), mnp.ones((2, 4)), embed, embed).shape
```

```python
#@tab pytorch
skip_gram(torch.ones((2, 1), dtype=torch.long),
          torch.ones((2, 4), dtype=torch.long), embed, embed).shape
```

```python
#@tab jax
skip_gram(jnp.ones((2, 1), dtype=jnp.int32),
          jnp.ones((2, 4), dtype=jnp.int32), embed, embed).shape
```

```python
#@tab tensorflow
skip_gram(tf.ones((2, 1), dtype=tf.int32),
          tf.ones((2, 4), dtype=tf.int32), embed, embed).shape
```

## Training

Before training the skip-gram model with negative sampling,
let's first define its loss function.

### Binary Cross-Entropy Loss

According to the definition of the loss function
for negative sampling in [subsec_negative-sampling](approx-training.md#subsec_negative-sampling), 
we will use 
the binary cross-entropy loss.

```python
#@tab mxnet
loss = gluon.loss.SigmoidBCELoss()
```

```python
#@tab pytorch
class SigmoidBCELoss(nn.Module):
    # Binary cross-entropy loss with masking
    def __init__(self):
        super().__init__()

    def forward(self, inputs, target, mask=None):
        out = nn.functional.binary_cross_entropy_with_logits(
            inputs, target, weight=mask, reduction="none")
        return out.mean(dim=1)

loss = SigmoidBCELoss()
```

```python
#@tab jax
def loss(inputs, target, mask=None):
    """Binary cross-entropy loss with masking."""
    out = optax.sigmoid_binary_cross_entropy(inputs, target)
    if mask is not None:
        out = out * mask
    return out.mean(axis=1)
```

```python
#@tab tensorflow
def loss(inputs, target, mask=None):
    """Binary cross-entropy loss with masking."""
    # Use raw per-element sigmoid BCE so we can apply the mask before reducing
    out = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=tf.cast(target, tf.float32),
        logits=tf.cast(inputs, tf.float32))
    if mask is not None:
        out = out * tf.cast(mask, tf.float32)
    return tf.reduce_mean(out, axis=1)
```

Recall our descriptions
of the mask variable
and the label variable in
[subsec_word2vec-minibatch-loading](word-embedding-dataset.md#subsec_word2vec-minibatch-loading).
The following
calculates the 
binary cross-entropy loss
for the given variables.

```python
#@tab pytorch, mxnet, jax
pred = d2l.tensor([[1.1, -2.2, 3.3, -4.4]] * 2)
label = d2l.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
mask = d2l.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
loss(pred, label, mask) * mask.shape[1] / mask.sum(axis=1)
```

```python
#@tab tensorflow
pred = d2l.tensor([[1.1, -2.2, 3.3, -4.4]] * 2)
label = d2l.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
mask = d2l.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=tf.float32)
loss(pred, label, mask) * mask.shape[1] / tf.reduce_sum(mask, axis=1)
```

Below shows
how the above results are calculated
(in a less efficient way)
using the
sigmoid activation function
in the binary cross-entropy loss.
We can consider 
the two outputs as
two normalized losses
that are averaged over non-masked predictions.

```python
def sigmd(x):
    return -math.log(1 / (1 + math.exp(-x)))

print(f'{(sigmd(1.1) + sigmd(2.2) + sigmd(-3.3) + sigmd(4.4)) / 4:.4f}')
print(f'{(sigmd(-1.1) + sigmd(-2.2)) / 2:.4f}')
```

### Initializing Model Parameters

We define two embedding layers
for all the words in the vocabulary
when they are used as center words
and context words, respectively.
The word vector dimension
`embed_size` is set to 100.

```python
#@tab mxnet
embed_size = 100
net = nn.Sequential()
net.add(nn.Embedding(input_dim=len(vocab), output_dim=embed_size),
        nn.Embedding(input_dim=len(vocab), output_dim=embed_size))
```

```python
#@tab pytorch
embed_size = 100
net = nn.Sequential(nn.Embedding(num_embeddings=len(vocab),
                                 embedding_dim=embed_size),
                    nn.Embedding(num_embeddings=len(vocab),
                                 embedding_dim=embed_size))
```

```python
#@tab jax
embed_size = 100
net = nnx.List([
    nnx.Embed(len(vocab), embed_size, rngs=nnx.Rngs(0)),
    nnx.Embed(len(vocab), embed_size, rngs=nnx.Rngs(1))])
```

```python
#@tab tensorflow
embed_size = 100
embed_v = keras.layers.Embedding(input_dim=len(vocab),
                                 output_dim=embed_size)
embed_u = keras.layers.Embedding(input_dim=len(vocab),
                                 output_dim=embed_size)
```

### Defining the Training Loop

The training loop is defined below. Because of the existence of padding, the calculation of the loss function is slightly different compared to the previous training functions.

```python
#@tab mxnet
def train(net, data_iter, lr, num_epochs, device=d2l.try_gpu()):
    net.initialize(device=device, force_reinit=True)
    trainer = gluon.Trainer(net.collect_params(), 'adam',
                            {'learning_rate': lr})
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[1, num_epochs])
    # Sum of normalized losses, no. of normalized losses
    metric = d2l.Accumulator(2)
    for epoch in range(num_epochs):
        timer, num_batches = d2l.Timer(), len(data_iter)
        for i, batch in enumerate(data_iter):
            center, context_negative, mask, label = [
                data.to_device(device) for data in batch]
            with autograd.record():
                pred = skip_gram(center, context_negative, net[0], net[1])
                l = (loss(pred.reshape(label.shape), label, mask) *
                     mask.shape[1] / mask.sum(axis=1))
            l.backward()
            trainer.step(batch_size)
            metric.add(l.sum(), l.size)
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[1],))
    print(f'loss {metric[0] / metric[1]:.3f}, '
          f'{metric[1] / timer.stop():.1f} tokens/sec on {str(device)}')
```

```python
#@tab pytorch
def train(net, data_iter, lr, num_epochs, device=d2l.try_gpu()):
    def init_weights(module):
        if type(module) == nn.Embedding:
            nn.init.xavier_uniform_(module.weight)
    net.apply(init_weights)
    net = net.to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[1, num_epochs])
    # Sum of normalized losses, no. of normalized losses
    metric = d2l.Accumulator(2)
    for epoch in range(num_epochs):
        timer, num_batches = d2l.Timer(), len(data_iter)
        for i, batch in enumerate(data_iter):
            optimizer.zero_grad()
            center, context_negative, mask, label = [
                data.to(device) for data in batch]

            pred = skip_gram(center, context_negative, net[0], net[1])
            l = (loss(pred.reshape(label.shape).float(), label.float(), mask)
                     / mask.sum(axis=1) * mask.shape[1])
            l.sum().backward()
            optimizer.step()
            metric.add(l.sum(), l.numel())
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[1],))
    print(f'loss {metric[0] / metric[1]:.3f}, '
          f'{metric[1] / timer.stop():.1f} tokens/sec on {str(device)}')
```

```python
#@tab jax
def train(net, data_iter, lr, num_epochs):
    optimizer = nnx.Optimizer(net, optax.adam(lr), wrt=nnx.Param)
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[1, num_epochs])

    @nnx.jit
    def train_step(net, optimizer, center, context_negative, mask, label):
        def compute_loss(model):
            pred = skip_gram(center, context_negative, model[0], model[1])
            l = (loss(pred.reshape(label.shape), label, mask)
                 / mask.sum(axis=1) * mask.shape[1])
            return l.sum(), l.size
        (loss_val, l_size), grads = nnx.value_and_grad(
            compute_loss, has_aux=True)(net)
        optimizer.update(net, grads)
        return loss_val, l_size

    for epoch in range(num_epochs):
        timer, num_batches = d2l.Timer(), len(data_iter)
        # Accumulate on device to avoid per-batch host syncs
        loss_sum, count = jnp.array(0.0), jnp.array(0, dtype=jnp.int32)
        for i, batch in enumerate(data_iter):
            center, context_negative, mask, label = batch
            loss_val, l_size = train_step(
                net, optimizer, center, context_negative, mask, label)
            loss_sum = loss_sum + loss_val
            count = count + l_size
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (float(loss_sum / count),))
    total_loss = float(loss_sum)
    total_count = int(count)
    print(f'loss {total_loss / total_count:.3f}, '
          f'{total_count / timer.stop():.1f} tokens/sec')
    return net
```

```python
#@tab tensorflow
def train(embed_v, embed_u, data_iter, lr, num_epochs):
    optimizer = keras.optimizers.Adam(learning_rate=lr)
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[1, num_epochs])
    # Sum of normalized losses, no. of normalized losses
    metric = d2l.Accumulator(2)
    # Count batches once, before training, to avoid re-iterating the dataset
    # every epoch just to size the animator.
    num_batches = int(tf.data.experimental.cardinality(data_iter).numpy())
    for epoch in range(num_epochs):
        timer = d2l.Timer()
        for i, batch in enumerate(data_iter):
            center, context_negative, mask, label = batch
            with tf.GradientTape() as tape:
                pred = skip_gram(center, context_negative, embed_v, embed_u)
                l = (loss(tf.reshape(pred, tf.shape(label)), label, mask)
                     / tf.reduce_sum(mask, axis=1) * tf.cast(
                         tf.shape(mask)[1], tf.float32))
                l_sum = tf.reduce_sum(l)
            params = embed_v.trainable_variables + embed_u.trainable_variables
            grads = tape.gradient(l_sum, params)
            optimizer.apply_gradients(zip(grads, params))
            metric.add(float(l_sum), int(tf.size(l)))
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[1],))
    print(f'loss {metric[0] / metric[1]:.3f}, '
          f'{metric[1] / timer.stop():.1f} tokens/sec')
```

Now we can train a skip-gram model using negative sampling.

```python
#@tab mxnet, pytorch
lr, num_epochs = 0.002, 5
train(net, data_iter, lr, num_epochs)
```

```python
#@tab jax
lr, num_epochs = 0.002, 5
net = train(net, data_iter, lr, num_epochs)
```

```python
#@tab tensorflow
lr, num_epochs = 0.002, 5
train(embed_v, embed_u, data_iter, lr, num_epochs)
```

<a id="subsec_apply-word-embed"></a>

## Applying Word Embeddings

After training the word2vec model,
we can use the cosine similarity
of word vectors from the trained model
to 
find words from the dictionary
that are most semantically similar
to an input word.

```python
#@tab mxnet
def get_similar_tokens(query_token, k, embed):
    W = embed.weight.data()
    x = W[vocab[query_token]]
    # Compute the cosine similarity. Add 1e-9 for numerical stability
    cos = mnp.dot(W, x) / mnp.sqrt(mnp.sum(W * W, axis=1) * mnp.sum(x * x) + 1e-9)
    topk = npx.topk(cos, k=k+1, ret_typ='indices').asnumpy().astype('int32')
    for i in topk[1:]:  # Remove the input words
        print(f'cosine sim={float(cos[i]):.3f}: {vocab.to_tokens(i)}')

get_similar_tokens('chip', 3, net[0])
```

```python
#@tab pytorch
def get_similar_tokens(query_token, k, embed):
    W = embed.weight.data
    x = W[vocab[query_token]]
    # Compute the cosine similarity. Add 1e-9 for numerical stability
    cos = torch.mv(W, x) / torch.sqrt(torch.sum(W * W, dim=1) *
                                      torch.sum(x * x) + 1e-9)
    topk = torch.topk(cos, k=k+1)[1].cpu().numpy().astype('int32')
    for i in topk[1:]:  # Remove the input words
        print(f'cosine sim={float(cos[i]):.3f}: {vocab.to_tokens(i)}')

get_similar_tokens('chip', 3, net[0])
```

```python
#@tab jax
def get_similar_tokens(query_token, k, embed):
    W = embed.embedding[...]
    x = W[vocab[query_token]]
    # Compute the cosine similarity. Add 1e-9 for numerical stability
    cos = jnp.dot(W, x) / jnp.sqrt(jnp.sum(W * W, axis=1) *
                                    jnp.sum(x * x) + 1e-9)
    topk = jnp.argsort(-cos)[:k + 1]
    for i in topk[1:]:  # Remove the input words
        print(f'cosine sim={float(cos[i]):.3f}: {vocab.to_tokens(int(i))}')

get_similar_tokens('chip', 3, net[0])
```

```python
#@tab tensorflow
def get_similar_tokens(query_token, k, embed):
    W = embed.embeddings
    x = W[vocab[query_token]]
    # Compute the cosine similarity. Add 1e-9 for numerical stability
    cos = tf.linalg.matvec(W, x) / tf.sqrt(
        tf.reduce_sum(W * W, axis=1) * tf.reduce_sum(x * x) + 1e-9)
    topk = tf.argsort(-cos)[:k + 1]
    for i in topk[1:]:  # Remove the input words
        print(f'cosine sim={float(cos[i]):.3f}: {vocab.to_tokens(int(i))}')

get_similar_tokens('chip', 3, embed_v)
```

## Summary

* We can train a skip-gram model with negative sampling using embedding layers and the binary cross-entropy loss.
* Applications of word embeddings include finding semantically similar words for a given word based on the cosine similarity of word vectors.

## Exercises

1. Using the trained model, find semantically similar words for other input words. Can you improve the results by tuning hyperparameters?
1. The loss that `train` reports is the binary cross-entropy averaged over
   the non-padded positions of each example. Example $i$ has $n_i$ context
   words and $K n_i$ noise words, where $K$ is `num_noise_words`.
    1. At initialization all dot products are close to zero. Show that the
       loss is then close to $\log 2 \approx 0.693$.
    1. Consider a predictor that outputs the same logit $b$ for every pair
       of a center word and a context or noise word. Find the $b$ that
       minimizes the loss, and show that the minimum is the binary entropy
       of $1/(K + 1)$, about 0.451 for $K = 5$. Show that the skip-gram
       model can represent this predictor although it has no bias terms.
    1. Compare both values with the loss in the training plot. What
       fraction of the decrease below $\log 2$ does the constant predictor
       already achieve?
1. The training loop multiplies the masked loss of each example by
   `mask.shape[1] / mask.sum(axis=1)`, so that each center word contributes
   the mean of the losses at its $(K + 1) n_i$ non-padded positions, where
   $n_i$ is its number of context words and $K$ the number of noise words
   per context word.
    1. Show that the negative sampling objective
       of [sec_approx_train](approx-training.md#sec_approx_train), a sum over all (center word, context
       word) pairs, instead gives every non-padded position the same weight.
    1. Relative to that objective, by what factor does the training loop
       weight the loss of one (center word, context word) pair, as a
       function of $n_i$? Which pairs does it weight up: those of center
       words near either end of a sentence or with a small sampled window,
       or the others?
1. `get_similar_tokens` compares center word vectors, the rows of `net[0]`
   (`embed_v` in TensorFlow).
    1. Pass the context word table `net[1]` (`embed_u`) instead, and
       compare the neighbors of "chip" and of two query words of your choice
       with those from the center word table.
    1. Write a variant that ranks every word $w$ by the cosine similarity
       between the center word vector $\mathbf{v}_q$ of the query word $q$
       and the context word vector $\mathbf{u}_w$, and report its five
       nearest words for "bank", "stock", and "president".
    1. Training increases $\mathbf{u}_w^\top \mathbf{v}_q$ for words $w$
       that occur near $q$. Explain why the variant of the previous part
       tends to return words that occur next to the query word, whereas the
       center word table tends to return words that occur in contexts
       similar to those of the query word.
1. When a training corpus is huge, we often sample context words and noise words for the center words in the current minibatch *when updating model parameters*. In other words, the same center word may have different context words or noise words in different training epochs. What are the benefits of this method? Try to implement this training method.

[Discussions](https://d2l.discourse.group/t/1335)
