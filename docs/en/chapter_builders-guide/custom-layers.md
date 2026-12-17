<a id="sec_custom_layer"></a>

# Custom Layers and Functions

A deep learning framework's built-in library covers the standard layers everyone
needed yesterday: linear projections, activation functions, dropout. Research
moves faster than release cycles, however, and a newly proposed layer can take
years to appear in official libraries. *RMSNorm*, a normalization layer that
rescales each activation vector to unit root-mean-square magnitude, is a case in
point: published in 2019 ([Zhang and Sennrich 2019](../references.md#bib-Zhang-Sennrich-2019)), it took years to reach
the standard layer libraries. Until then, every codebase that wanted
RMSNorm either implemented it by hand or imported a third-party version. To
behave like a first-class built-in layer, any custom layer we write must plug
seamlessly into the framework: its parameters must reach the optimizer, its
state must serialize into checkpoints and migrate onto GPUs, and it must slot
into sequential and custom containers alongside built-in layers.

Sometimes the obstacle is not the forward operation at all, but its derivative.
To squeeze an 8-billion-parameter model ([sec_model_construction](model-construction.md#sec_model_construction)) into
tight memory, practitioners often quantize weights down to 4-bit integers,
cutting storage to just 4 GB (a quarter of 16-bit floating point). Quantizing a
finished model needs no gradients. *Training* with quantized weights in the
forward pass does, and there the rounding is in the way: it has derivative zero
almost everywhere, so any weight quantized inside the forward pass receives zero
gradient and stops learning.

In this section, we build both kinds of extensions. Because every framework
operation (optimization, checkpointing, and device movement) walks registered
state in the module tree ([sec_model_construction](model-construction.md#sec_model_construction)), subclassing the
base module and registering our tensors is all it takes for a custom layer to
participate automatically. We progress through four concrete examples: a
stateless layer, `RMSNorm` with a learned parameter, a random-features layer
holding fixed non-trainable buffers, and a custom backward pass (the
*straight-through estimator*) that lets gradients flow through rounding.

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

## Layers without Parameters

We start with the simplest possible custom layer: one that holds no state at
all. `CenteredLayer` subtracts the global mean from its input tensor. To build it,
we subclass the framework's base module and implement only the forward pass.

```python
class CenteredLayer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, X):
        return X - X.mean()
```

The vector `[1, 2, 3, 4, 5]` has mean 3, so `CenteredLayer` shifts it to run
from $-2$ to $2$:

```python
layer = CenteredLayer()
layer(torch.tensor([1.0, 2, 3, 4, 5]))
```

Because `CenteredLayer` shares the exact same module interface as built-in
layers, we can drop it directly into a sequential container after a linear layer
to center its outputs. The resulting mean should vanish; in floating-point
arithmetic, seeing a tiny residual around $10^{-8}$ or smaller is ordinary
rounding error rather than a bug.

```python
net = nn.Sequential(nn.Linear(8, 128), CenteredLayer())
Y = net(torch.rand(4, 8))
Y.mean()
```

## Layers with Parameters

In [sec_numerical_stability](../chapter_multilayer-perceptrons/numerical-stability-and-init.md#sec_numerical_stability), we saw how activation scales can drift
across depth depending on layer weights. A *normalization layer* removes that
sensitivity by rescaling each activation vector to a controlled magnitude and
giving the network a learned scale parameter to adjust it instead. We explore
this family in depth starting in [sec_batch_norm](../chapter_convolutional-modern/batch-norm.md#sec_batch_norm); here, we implement
its cleanest member, *RMSNorm*.

### RMSNorm

Given an input vector $\mathbf{x} \in \mathbb{R}^d$ with root mean square
$\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2}$, RMSNorm divides $\mathbf{x}$ by its
RMS and scales the result elementwise by a learned *gain* vector
$\mathbf{g} \in \mathbb{R}^d$:

$$
\textrm{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \mathbf{g}.
$$

A small constant $\epsilon$ (such as $10^{-6}$) guards against division by
zero. With $\mathbf{g}$ initialized to $\mathbf{1}$, the output always has root
mean square close to 1 regardless of the input's scale. For example, for
$\mathbf{x} = (3, 4)$, the mean square is $(9 + 16)/2 = 12.5$ and the RMS is
$3.536$, yielding $(0.849, 1.131)$, and rescaling the input to $(300, 400)$
produces the exact same output. Geometrically ([Figure](#fig_bg_rmsnorm)),
RMSNorm preserves the direction of $\mathbf{x}$ while projecting it onto the
sphere of radius $\sqrt{d}$, after which $\mathbf{g}$ stretches each coordinate
axis.

<a id="fig_bg_rmsnorm"></a>

![RMSNorm in two dimensions. Left: with gain 1, every input (blue) moves along its ray from the origin onto the circle of radius $\sqrt{2}$ (orange); two inputs on the same ray, at lengths 0.6 and 2.9, land on the same point. Right: the gain $\mathbf{g} = (1.5, 0.5)$ stretches the circle into an ellipse with semi-axes $1.5\sqrt{2}$ and $0.5\sqrt{2}$.](../../../assets/en/img/bg-rmsnorm.svg)

**Figure.** RMSNorm in two dimensions. Left: with gain 1, every input (blue) moves along its ray from the origin onto the circle of radius $\sqrt{2}$ (orange); two inputs on the same ray, at lengths 0.6 and 2.9, land on the same point. Right: the gain $\mathbf{g} = (1.5, 0.5)$ stretches the circle into an ellipse with semi-axes $1.5\sqrt{2}$ and $0.5\sqrt{2}$.

RMSNorm streamlines *layer normalization* ([Ba et al. 2016](../references.md#bib-Ba-Kiros-Hinton-2016)), which
additionally subtracts each example's mean (like a per-row `CenteredLayer`) and
adds a learned bias after rescaling. Zhang and Sennrich showed that dropping
mean-centering rarely hurts performance while cutting computation, which is why
many modern language models, including Llama 3 8B
([Grattafiori et al. 2024](../references.md#bib-Grattafiori-Dubey-Jauhri-ea-2024)) ([sec_model_construction](model-construction.md#sec_model_construction)), adopt
RMSNorm throughout.

Because $\mathbf{g}$ must be trained, the layer registers it as a parameter
([sec_parameters](parameters-state-memory.md#sec_parameters)); the rest of the implementation mirrors the formula
directly.

In PyTorch, assigning a tensor wrapped in `nn.Parameter` to an attribute
registers it.

```python
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, X):
        rms = X.pow(2).mean(-1, keepdim=True).add(self.eps).sqrt()
        return self.gain * X / rms
```

We test `RMSNorm` on $(3, 4)$ and on the 100-fold rescaled vector
$(300, 400)$; both rows should map to $(0.849, 1.131)$:

```python
norm = RMSNorm(2)
norm(torch.tensor([[3.0, 4.0], [300.0, 400.0]]))
```

### Registration

Why wrap RMSNorm inside a module subclass rather than calling a plain function
with a standalone gain tensor? Because module registration automatically grants
our custom layer all four capabilities of built-in layers: parameter discovery
by optimizers, composability inside containers, checkpoint serialization, and
device migration ([sec_model_construction](model-construction.md#sec_model_construction), [sec_parameters](parameters-state-memory.md#sec_parameters)).
We verify this end to end by sandwiching `RMSNorm` between two linear layers,
taking one gradient step so the gain moves off ones, and copying the full state
into a freshly initialized clone, after which both models should produce
identical outputs ([sec_read_write](saving-loading.md#sec_read_write) extends this to disk checkpoints).

```python
net = nn.Sequential(nn.Linear(20, 8), RMSNorm(8), nn.Linear(8, 2))
X = torch.randn(4, 20)
optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
net(X).pow(2).sum().backward()
optimizer.step()
clone = nn.Sequential(nn.Linear(20, 8), RMSNorm(8), nn.Linear(8, 2))
clone.load_state_dict(net.state_dict())
net[1].gain.data, torch.equal(net(X), clone(X))
```

Sure enough, the gain updates away from ones and the clone matches the trained
model bit for bit, with zero boilerplate inside `RMSNorm` beyond registering
`self.gain`.

### Comparison with Framework Implementations

Passing the integration checks proves our layer plugs into the framework
properly, not that its math is bug-free. Whenever a library offers a native
equivalent, testing our custom implementation against it with non-trivial
weights provides an immediate numerical sanity check.

We set a non-trivial gain (`linspace(0.5, 1.5, 8)`) on both our custom `RMSNorm` and the native `nn.RMSNorm` and verify that their outputs match:

```python
ours, native = RMSNorm(8), nn.RMSNorm(8, eps=1e-6)
with torch.no_grad():
    ours.gain.copy_(torch.linspace(0.5, 1.5, 8))
    native.weight.copy_(ours.gain)
X = torch.randn(16, 8)
torch.allclose(ours(X), native(X))
```

Whenever a built-in library layer matches your specification, prefer it in
production for maintenance and fused-kernel speed; write custom layers for
novel operations or modifications the library lacks.

## Layers with Fixed State

Some layers depend on arrays that are neither learned by gradient descent nor
recomputed from scratch on every call: they are generated once at construction
and must remain fixed for the lifetime of the model. A classic example is a
*random features* layer ([Rahimi and Recht 2007](../references.md#bib-Rahimi-Recht-2007)), which projects a minibatch
$\mathbf{X}$ through a fixed standard-normal matrix
$\mathbf{W} \in \mathbb{R}^{d \times D}$, shifts by random phases
$\mathbf{b} \in \mathbb{R}^D$ drawn uniformly from $[0, 2\pi]$, and applies
cosine elementwise:

$$\mathbf{Z} = \sqrt{2/D}\, \cos(\mathbf{X}\mathbf{W} + \mathbf{b}).$$

Each row of $\mathbf{Z}$ provides $D$ fixed nonlinear features—remarkably, even
without ever updating $\mathbf{W}$ or $\mathbf{b}$, a single trainable linear
layer placed on top can approximate rich nonlinear functions.

Just like the running statistics in `Standardizer` ([subsec_params_buffers](parameters-state-memory.md#subsec_params_buffers)),
$\mathbf{W}$ and $\mathbf{b}$ must stay fixed during optimization yet travel
with the model in checkpoints and across devices. We therefore register them as
buffers:

```python
class RandomFeatures(nn.Module):
    def __init__(self, d, num_features):
        super().__init__()
        self.register_buffer('W', torch.randn(d, num_features))
        self.register_buffer('b', 2 * torch.pi * torch.rand(num_features))

    def forward(self, X):
        return (2 / self.b.numel()) ** 0.5 * torch.cos(X @ self.W + self.b)
```

We now put `RandomFeatures` to work by fitting $y = \sin(3x)$ across 100 evenly
spaced points in $[-2, 2]$ using 500 random features feeding a single linear
layer trained with Adam. Because $\mathbf{W}$ and $\mathbf{b}$ are registered as
buffers rather than parameters, handing the whole model to the optimizer updates
only the linear head:

```python
x = torch.linspace(-2, 2, 100)
X, y = x.reshape(-1, 1), torch.sin(3 * x)

def mse(net, X, y):
    return ((net(X)[:, 0] - y) ** 2).mean()

net = nn.Sequential(RandomFeatures(1, 500), nn.Linear(500, 1))
optimizer = torch.optim.Adam(net.parameters(), lr=0.05)
for _ in range(500):
    optimizer.zero_grad()
    mse(net, X, y).backward()
    optimizer.step()
print(f'mean squared error {mse(net, X, y):.2g}')
d2l.plot(x, [y, net(X)[:, 0].detach()], 'x', 'y',
         legend=['sin(3x)', 'fit'], figsize=(4.5, 2.5))
```

The learned combination tracks $\sin(3x)$ closely, driving the mean squared
error below 0.01 (compared with 0.5 for a constant zero baseline).

Now watch what happens if a checkpoint saves only the trained linear head: a
freshly instantiated model draws a completely different $\mathbf{W}$ and
$\mathbf{b}$, feeding the linear layer features it has never seen. Below we
compare restoring just the linear head against restoring the full state,
buffers included:

```python
fresh = nn.Sequential(RandomFeatures(1, 500), nn.Linear(500, 1))
fresh[1].load_state_dict(net[1].state_dict())
print(f'linear layer only: mean squared error {mse(fresh, X, y):.2g}')
fresh.load_state_dict(net.state_dict())
print(f'full state:        mean squared error {mse(fresh, X, y):.2g}')
```

Loading only the linear weights causes the MSE to explode by more than two
orders of magnitude (no better than predicting zero), whereas restoring the full
state including the buffers recovers the trained fit exactly.

This exact same buffer mechanism stores non-trainable tables and running
statistics across later chapters, such as the running mean and variance of batch
normalization ([sec_batch_norm](../chapter_convolutional-modern/batch-norm.md#sec_batch_norm)).

## Functions with Custom Gradients

Up to now we have written forward passes and trusted automatic differentiation
to supply the backward pass. Autograd differentiates every operation faithfully,
which is occasionally the very thing that gets in our way. Return to the 4-bit
quantization example from the opening: rounding weights to integers in the
forward pass is piecewise constant, so its true derivative is zero almost
everywhere—leaving every weight behind a rounding step with zero gradient:

```python
w = torch.tensor([0.9, 1.4, 2.6], requires_grad=True)
w.round().sum().backward()
w.grad
```

Mathematically, a zero gradient is exact; practically, it halts learning dead in
its tracks. The *straight-through estimator* (STE)
([Bengio et al. 2013](../references.md#bib-Bengio-Leonard-Courville-2013)) sidesteps this by decoupling the two
directions: the forward pass still rounds to integers, while the backward pass
pretends rounding were the identity function and passes the upstream gradient
through unchanged (derivative 1). Although deliberately *not* the true
derivative, it works well in practice because the staircase $\textrm{round}(x)$
never deviates by more than $1/2$ from the identity ([Figure](#fig_bg_ste)).
Since autograd cannot invent a surrogate derivative that differs from the
forward function, we supply the backward rule explicitly.

<a id="fig_bg_ste"></a>

![The straight-through estimator. Forward: the staircase round(x) stays close to the identity (dashed). Backward: the true derivative of rounding is zero almost everywhere; the estimator uses the derivative of the identity, 1, instead.](../../../assets/en/img/bg-ste.svg)

**Figure.** The straight-through estimator. Forward: the staircase round(x) stays close to the identity (dashed). Backward: the true derivative of rounding is zero almost everywhere; the estimator uses the derivative of the identity, 1, instead.

In PyTorch the tool is a subclass of `torch.autograd.Function` with the two
directions as static methods:

```python
class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X):
        return X.round()

    @staticmethod
    def backward(ctx, grad_output):
        # Treat the forward pass as the identity: pass the gradient on
        return grad_output
```

Always invoke `RoundSTE.apply(X)` (calling `forward` directly bypasses autograd registration); if `backward` needs forward tensors, save them via `ctx.save_for_backward`.

We verify our custom backward rule by multiplying the rounded weights by
$(1, 2, 3)$ and summing: the straight-through estimator should deliver
$(1, 2, 3)$ directly as the gradient with respect to $\mathbf{w}$:

```python
w.grad = None
y = (RoundSTE.apply(w) * torch.tensor([1.0, 2.0, 3.0])).sum()
y.backward()
w.grad
```

The gradient passes straight back to $\mathbf{w}$ as if rounding were the
identity, while the forward pass still operates on integer-rounded weights. Can
gradient descent actually learn through this surrogate? Below we fit an eight-weight
linear model whose weights are rounded to integers during the forward pass on
synthetic data generated by weights drawn uniformly from $[-7, 7]$ (the
symmetric part of the 4-bit signed range $[-8, 7]$). Starting from $\mathbf{w} = \mathbf{0}$, we compare plain
rounding against the straight-through estimator, alongside the initial loss and
the loss of the rounded true weights, a reference point (rounding each weight
separately is not the best integer fit):

```python
X = torch.randn(256, 8)
w_true = torch.empty(8).uniform_(-7, 7)
y = X @ w_true

def fit(rnd, X, y, num_steps=100, lr=0.05):
    w = torch.zeros(8, requires_grad=True)
    optimizer = torch.optim.SGD([w], lr=lr)
    for _ in range(num_steps):
        loss = ((X @ rnd(w) - y) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()

print(f'start {(y ** 2).mean():.3g}, '
      f'rounding {fit(torch.round, X, y):.3g}, '
      f'straight-through {fit(RoundSTE.apply, X, y):.3g}, '
      f'rounded target {((X @ w_true.round() - y) ** 2).mean():.3g}')
```

With plain rounding, every gradient is zero and the loss never budges from its
starting value. With the straight-through estimator, the loss plunges from tens
or hundreds down to 1 or 2, within a small factor of the loss of the rounded
ground-truth weights. A deliberately approximate surrogate gradient successfully
trains a quantized model.

The identity is just one possible surrogate. A full 4-bit quantizer also clamps
its inputs to $[-8, 7]$, so practical implementations often pass gradients only
inside the representable range and zero them out in the saturated exterior (see
the exercises). Choosing the right surrogate is a modeling decision tailored to
the operation it approximates.

When the surrogate *is* the identity, there is an elegant one-line trick that
avoids writing a custom autograd function altogether, and it is what you will most
often encounter in production code. Using a *stop-gradient* operator (which acts
as the identity in the forward pass and has zero derivative in the backward
pass), writing $X + \textrm{stop}(\textrm{round}(X) - X)$ evaluates to
$\textrm{round}(X)$ forward while differentiating solely through the leading
$X$ backward. We still need the full custom-backward mechanism for non-identity
surrogates like clipped quantizers, but for plain straight-through rounding,
both definitions match identically in values and gradients:

In PyTorch the stop-gradient operation is the method `detach()`, which
returns a tensor with the same values that autograd treats as a constant.

```python
def round_ste2(X):
    return X + (X.round() - X).detach()

def grad_of(f):
    w.grad = None
    (f(w) * torch.tensor([1.0, 2.0, 3.0])).sum().backward()
    return w.grad

(torch.allclose(RoundSTE.apply(w), round_ste2(w)),
 torch.allclose(grad_of(RoundSTE.apply), grad_of(round_ste2)))
```

A backward rule written by hand can be wrong, and nothing in the forward pass
will show it. The standard test is a *gradient check*: perturb each input by a
small amount, measure how much the output changes, and compare this
finite-difference slope with the gradient that the rule returns. Below we check a
smooth built-in function and our straight-through rule:

```python
def check(f):
    x = torch.tensor([0.9, 1.4, 2.6], dtype=torch.float64, requires_grad=True)
    return torch.autograd.gradcheck(f, (x,), raise_exception=False)

check(torch.tanh), check(RoundSTE.apply)
```

The built-in function passes and the straight-through estimator fails. This
failure is by design. The forward pass is a staircase, whose slope is zero
wherever a finite difference can measure it, while our backward rule reports a
slope of one. A gradient check therefore tells us whether a rule is the
derivative of its forward pass, not whether the rule is useful. Run it on every
rule that is meant to be exact, such as the clamp in the exercises.

Keep in mind that a custom gradient overrides the derivative of an expression
built from existing tensor primitives; writing custom GPU kernels from scratch
is a separate systems discipline outside our scope, though
[chap_performance](../chapter_computational-performance/index.md#chap_performance) covers how to maximize speed using the primitives
frameworks already supply.

One vital question remains about layers like `RMSNorm`: is their floating-point
arithmetic actually safe? Squaring activations and summing them can easily
overflow in 16-bit formats. In [sec_numerics](numerics.md#sec_numerics), we examine numerical
formats and mixed-precision training directly.

## Summary

A custom layer is simply a subclass of the framework's base module implementing
a forward pass; registering its tensors handles optimization, containers,
checkpointing, and device placement automatically. Learned weights are
registered as parameters (as with the gain of `RMSNorm`), while fixed
non-trainable tensors (such as the random projections in `RandomFeatures`) are
registered as buffers so checkpoints preserve them without exposing them to the
optimizer. When an operation's true derivative is uninformative—such as
rounding—a custom backward rule like the straight-through estimator (or its
stop-gradient shortcut) lets training proceed. Whenever a built-in library layer
matches your specification, prefer it for maintenance and fused-kernel speed.

## Exercises

1. [code] **Scale invariance of RMSNorm.** ● Set $\epsilon = 0$.
    1. Show that $\textrm{RMSNorm}(c\mathbf{x}) = \textrm{RMSNorm}(\mathbf{x})$
       for every $c > 0$.
    1. Differentiate both sides with respect to $c$ at $c = 1$ and conclude
       that the Jacobian $\mathbf{J}$ of RMSNorm at $\mathbf{x}$ satisfies
       $\mathbf{J}\mathbf{x} = \mathbf{0}$.
    1. Conclude that the gradient of any loss with respect to the input
       $\mathbf{x}$ of RMSNorm is orthogonal to $\mathbf{x}$, and check
       this with automatic differentiation for a random $\mathbf{x}$ and a
       random linear loss. What does a small gradient step do to the
       length of $\mathbf{x}$?

2. [code] **RMSNorm bias.** Add an optional learned bias $\mathbf{b}$ to
   `RMSNorm` (a shift applied after the gain, restoring part of what layer
   normalization had), and verify that the state dict of a model containing
   it grows by the expected entry. Then place the layer directly before a
   linear layer with weight $\mathbf{W}$ and bias $\mathbf{c}$, and show
   that $\mathbf{b}$ can be folded into $\mathbf{c}$ without changing the
   outputs. What is the folded bias?

3. [code] **Random features approximate a kernel.** Let $\mathbf{w}$ have
   independent standard normal entries and $b$ be uniform on $[0, 2\pi]$.
    1. Using
       $\cos\alpha\cos\beta = \frac{1}{2}(\cos(\alpha - \beta) + \cos(\alpha + \beta))$
       and $\mathbb{E}[\cos(\mathbf{w}^\top\mathbf{u})] = \exp(-\|\mathbf{u}\|^2/2)$,
       show that the features $\mathbf{z}(\mathbf{x})$ of `RandomFeatures`
       satisfy
       $\mathbb{E}[\mathbf{z}(\mathbf{x})^\top \mathbf{z}(\mathbf{x}')] = \exp(-\|\mathbf{x} - \mathbf{x}'\|^2/2)$
       for every number $D$ of features.
    1. Check this numerically for two inputs at distance 1, with $D = 10$,
       100, 1,000, and 10,000, averaging the error over several layers for
       each $D$. How does the error shrink as $D$ grows?
    1. Repeat the fit of $\sin(3x)$ from this section with $D = 5$ and
       $D = 50$ features, and with a linear model on $x$ alone in place of
       the random features. What error does each reach, and why?

    *Adapted from ([Rahimi and Recht 2007](../references.md#bib-Rahimi-Recht-2007)).*

4. [code] **A clamp with a custom gradient.** Implement an
   `autograd.Function` whose forward is `X.clamp(lo, hi)` and whose backward
   passes the gradient only where the input lay strictly inside the clamp
   range. Compare its gradients with those of the native `torch.clamp` for
   inputs inside, outside, and exactly on the boundary. Which convention
   does the native operation use at the boundary?

    *Adapted from the PyTorch tutorial
    [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html)
    and the JAX notebook
    [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html).*

[Discussions](https://d2l.discourse.group/t/36755)
