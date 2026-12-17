<a id="sec_linear_scratch"></a>

# Linear Regression Implementation from Scratch

Now that we have the theory of linear regression ([sec_linear_regression](linear-regression.md#sec_linear_regression)) and a synthetic dataset with known ground-truth parameters ([sec_synthetic-regression-data](synthetic-regression-data.md#sec_synthetic-regression-data)), we are ready to put both into code. In this section, we build every component of the training pipeline from scratch—parameter initialization, the linear forward pass, the squared loss, automatic differentiation, the minibatch iterator, and the SGD update loop—relying only on basic tensor arithmetic and automatic differentiation. Writing each step by hand strips away hidden machinery so we can see how gradients flow and how hyperparameters such as the learning rate shape convergence. Once every moving part is clear, [sec_oo-design](oo-design.md#sec_oo-design) organizes these components into reusable classes (`Module`, `DataModule`, and `Trainer`), and [sec_linear_concise](linear-regression-concise.md#sec_linear_concise) re-expresses the same model in a handful of lines using framework layers, built-in loss functions, and optimizers.

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

## Model, Loss, and Gradient

Let us start by generating $2{,}000$ synthetic examples ($1{,}000$ for training and $1{,}000$ for validation) with true parameters $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$, and noise $\sigma = 0.01$:

```python
w_star, b_star, noise = d2l.tensor([2, -3.4]), 4.2, 0.01
X, y = d2l.synthetic_data(w_star, b_star, noise, 2000)
X_train, y_train, X_val, y_val = X[:1000], y[:1000], X[1000:], y[1000:]
```

### The Parameters

Our model has a weight vector $\mathbf{w} \in \mathbb{R}^2$ and a scalar bias $b \in \mathbb{R}$. We initialize the weights with small random draws from $\mathcal{N}(0, 0.01^2)$ and set the bias to $0$ (for linear regression, starting from all zeros works just as well—see Exercise [Exercise](#ex_linear-regression-scratch-initialization)—though breaking symmetries with random weights becomes essential once we stack hidden layers in [chap_perceptrons](../chapter_multilayer-perceptrons/index.md#chap_perceptrons)).

We set `requires_grad=True` on both tensors so PyTorch's autograd engine records every operation involving them.

```python
def init_params(sigma=0.01):
    w = torch.normal(0, sigma, (2, 1), requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    return w, b
```

### The Forward Pass

Given a minibatch design matrix $\mathbf{X} \in \mathbb{R}^{|\mathcal{B}| \times d}$, parameters $\mathbf{w} \in \mathbb{R}^{d \times 1}$, and scalar bias $b$, the linear prediction $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$ is a single matrix-vector product plus a broadcasted addition:

```python
def linreg(X, w, b):
    """The linear regression model."""
    return d2l.matmul(X, w) + b
```

### The Loss

Next we implement the mean squared error $L(\mathbf{w}, b) = \frac{1}{2|\mathcal{B}|}\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$. We reshape `y` into a column vector `(-1, 1)` to match `y_hat`: if one tensor had shape `(n, 1)` and the other `(n,)`, subtracting them would silently broadcast into an `(n, n)` matrix of all pairwise differences. What makes this bug treacherous is that training does not fail. The mean over all $n^2$ squared differences is smallest when every prediction equals the average label, so SGD drives $\mathbf{w}$ to $\mathbf{0}$ and $b$ to $\bar{y}$, and the loss falls smoothly to half the variance of the labels, $\frac{1}{2}(2^2 + 3.4^2) \approx 7.8$ for our data. A falling loss curve is therefore weak evidence that the code is right. Later in this section we check the loss against the value it should reach, and the parameters against the truth.

```python
def squared_loss(y_hat, y):
    """Half the squared error, averaged over the minibatch."""
    return d2l.reduce_mean((y_hat - d2l.reshape(y, (-1, 1))) ** 2 / 2)
```

### The Gradient

Before letting automatic differentiation take over, let us check on a single minibatch of 32 examples that automatic differentiation produces the same gradients as our hand-derived formulas from [subsec_linear-regression-minibatch-sgd](linear-regression.md#subsec_linear-regression-minibatch-sgd):

<a id="eq_linreg-scratch-expected-loss"></a>

$$\frac{\partial L}{\partial \mathbf{w}} = \frac{1}{|\mathcal{B}|} \mathbf{X}^\top (\hat{\mathbf{y}} - \mathbf{y}), \qquad \frac{\partial L}{\partial b} = \frac{1}{|\mathcal{B}|} \sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)}).$$
<a id="eq_linreg_grad_by_hand"></a>

Let us slice out the first 32 training examples `(Xb, yb)` and compare the analytical gradients with automatic differentiation:

```python
Xb, yb = X_train[:32], y_train[:32]
w, b = init_params()
```

```python
squared_loss(linreg(Xb, w, b), yb).backward()
with torch.no_grad():
    r = linreg(Xb, w, b) - yb                # One error per example
    by_hand = torch.cat([Xb.T @ r, r.sum(0, keepdim=True)]) / len(yb)
    by_autograd = torch.cat([w.grad, b.grad[None]])
print('gradient:', d2l.numpy(by_autograd).reshape(-1).round(4))
print(f'largest difference: {float(abs(by_hand - by_autograd).max()):.1g}')
```

The largest entrywise discrepancy is zero (or at most $\sim 10^{-7}$, `float32`
rounding precision), confirming that autograd computes the minibatch
gradient we expect. From here on, we let the framework differentiate our forward pass and loss automatically.

## Training from Scratch

### The Update

At each step, we update the parameters in the direction opposite their gradients, $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta\,(\nabla_{\mathbf{w}} L, \nabla_b L)$, taking care not to record the parameter update itself inside the computational graph.

### Minibatches

To sweep through the dataset in random minibatches of size $|\mathcal{B}|$, our generator `minibatches` draws a fresh random permutation of the indices $0, \ldots, n - 1$ at the start of each epoch and yields successive slices of size `batch_size` (Exercise [Exercise](#ex_linear-regression-scratch-why-reshuffle)):

```python
def minibatches(X, y, batch_size):
    """Minibatches of (X, y), in a new random order on every call."""
    indices = np.random.permutation(len(X))
    for i in range(0, len(indices), batch_size):
        batch = indices[i : i + batch_size]
        yield X[batch], y[batch]
```

With $1{,}000$ training examples and `batch_size=32`, one epoch yields
$\lceil 1000 / 32 \rceil = 32$ minibatches: $31$ full batches of $32$ examples
plus one remainder batch of $8$. Let us inspect one pass over the generator and
see what happens if we accidentally iterate over the *same* generator a second
time.

```python
loader = minibatches(X_train, y_train, 32)
sizes = [len(y) for X, y in loader]
print(f'{len(sizes)} minibatches, the last of size {sizes[-1]}')
print(f'second pass: {len([y for X, y in loader])} minibatches')
```

Each yielded pair `(Xb, yb)` has shapes `(32, 2)` and `(32, 1)`. The first pass (one *epoch*) yields all $32$ minibatches as expected, while the second pass
yields zero. A Python generator is single-use and exhausts silently once
consumed, which is why our training loop calls `minibatches(...)` fresh at the
start of every epoch.

### The Training Loop

We now assemble the complete training loop in `train(lr, num_epochs, batch_size)`. In each epoch, we iterate over `minibatches(X, y, batch_size)`, compute the minibatch loss, differentiate it with respect to `w` and `b`, and apply the SGD step:

```python
def train(lr, num_epochs=10, batch_size=32):
    w, b = init_params()
    val_losses = []
    for epoch in range(num_epochs):
        for Xb, yb in minibatches(X_train, y_train, batch_size):
            loss = squared_loss(linreg(Xb, w, b), yb)  # forward pass, loss
            loss.backward()                            # backward pass
            with torch.no_grad():                      # not recorded:
                for param in (w, b):
                    param -= lr * param.grad           # update
                    param.grad.zero_()                 # clear
        with torch.no_grad():
            val_losses.append(squared_loss(linreg(X_val, w, b), y_val).item())
    return w, b, val_losses
```

The loop ends by clearing each gradient, because PyTorch adds a new gradient to the stored one instead of replacing it ([sec_autograd](../chapter_preliminaries/autograd.md#sec_autograd)).

Notice that the core training loop is only a dozen lines of code, and those same four steps (forward pass $\rightarrow$ loss $\rightarrow$ backward pass $\rightarrow$ parameter update, drawn in [Figure](#fig_linreg_sgd_cycle)) train every deep network in the rest of this book.

<a id="fig_linreg_sgd_cycle"></a>

![One step of minibatch SGD. The forward pass computes the predictions for a minibatch, the loss reduces them to a single number, the backward pass differentiates that number with respect to the parameters, and the update moves the parameters against the gradient. The cycle then repeats with the next minibatch.](../../../assets/en/img/mdl-linreg-sgd-cycle.svg)

**Figure.** One step of minibatch SGD. The forward pass computes the predictions for a minibatch, the loss reduces them to a single number, the backward pass differentiates that number with respect to the parameters, and the update moves the parameters against the gradient. The cycle then repeats with the next minibatch.

## Checking the Implementation

### The Expected Loss

How small should the loss become when training succeeds? Even at the true parameters $(\mathbf{w}^*, b^*)$, the residuals equal the Gaussian noise $\hat{y}^{(i)} - y^{(i)} = -\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$, so the expected loss is the *irreducible noise floor*:

$$\mathbb{E}\left[L(\mathbf{w}^*, b^*)\right] = \frac{1}{2}\,\mathbb{E}\left[\epsilon^2\right] = \frac{1}{2}\sigma^2 = \frac{1}{2}(0.01)^2 = 0.00005.$$

At initialization ($\mathbf{w} \approx \mathbf{0}, b = 0$), by contrast, the residual is $-y = -(\mathbf{x}^\top\mathbf{w}^* + b^* + \epsilon)$, which has mean $-b^* = -4.2$ and variance $\|\mathbf{w}^*\|_2^2 + \sigma^2 = 2^2 + (-3.4)^2 + 0.01^2 = 15.5601$. Thus the expected initial loss is

$$\mathbb{E}\left[L(\mathbf{0}, 0)\right] = \frac{1}{2}\left((b^*)^2 + \|\mathbf{w}^*\|_2^2 + \sigma^2\right) = \frac{1}{2}(17.64 + 15.5601) \approx 16.6.$$

Over the course of training, we therefore expect the loss to plunge by five orders of magnitude, from roughly $16.6$ down to the noise floor $0.00005$.

The same computation also predicts how *fast* the loss should fall. At arbitrary
parameters, the residual is
$r = \mathbf{x}^\top(\mathbf{w} - \mathbf{w}^*) + (b - b^*) - \epsilon$. Because
the two features are independent standard normal variables and the noise is
independent of both, every cross term has expectation zero, and

$$\mathbb{E}\left[L(\mathbf{w}, b)\right] = \tfrac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + \tfrac{1}{2}(b - b^*)^2 + \tfrac{1}{2}\sigma^2.$$

The gradient of this expected loss with respect to $(\mathbf{w}, b)$ is simply
the *parameter error* $(\mathbf{w} - \mathbf{w}^*, b - b^*)$, so a gradient step
of size $\eta$ shrinks the parameter error by the factor $1 - \eta$ and the
*excess loss* above the floor by $(1 - \eta)^2$. Minibatch gradients match the
expected gradient only on average, so this gives an approximate trajectory rather
than an exact identity. At $\eta = 0.03$, one epoch of $32$ minibatch updates
should reduce the excess loss by a factor of roughly
$1 / (1 - 0.03)^{64} \approx 7$.

### The Training Run

Let us run `train` for 10 epochs with learning rate $\eta = 0.03$ and minibatch size $|\mathcal{B}| = 32$, plotting the validation loss after each epoch on a logarithmic scale:

```python
w, b, val_losses = train(lr=0.03)
d2l.plot(list(range(1, 11)), val_losses, xlabel='epoch',
         ylabel='validation loss', yscale='log')
```

Sure enough, the validation loss plunges along a straight line, dropping roughly
$7\times$ per epoch before flattening out near the predicted floor of
$5 \times 10^{-5}$ around epoch 7 or 8. Let us compare the measured excess loss
against our closed-form prediction epoch by epoch over the first seven epochs.

```python
floor = noise ** 2 / 2                              # sigma^2 / 2
excess = (float(d2l.reduce_sum(w_star ** 2)) + b_star ** 2) / 2  # 16.6
for epoch, loss in enumerate(val_losses[:7], start=1):
    excess *= (1 - 0.03) ** (2 * 32)                # 32 steps per epoch
    print(f'epoch {epoch}: measured {loss - floor:.1e}, '
          f'predicted {excess:.1e}')
```

Measured and predicted excess losses track each other tightly over the early
epochs and gradually drift apart, by at most a modest factor of 3 or 4 by
epoch 7. Why the slight drift? Our idealized prediction assumed the sample
covariance matrix
$\mathbf{H} = \frac{1}{n}\sum_i \tilde{\mathbf{x}}^{(i)}(\tilde{\mathbf{x}}^{(i)})^\top$
(see exercise [Exercise](#ex_linear-regression-scratch-stability)) equals the exact
identity matrix. On a finite sample of $1{,}000$ examples, its eigenvalues sit
within roughly $10\%$ of $1$, and over several epochs these small deviations
compound, so the empirical run drifts slightly ahead of or behind the idealized
prediction. Both the decay rate and the noise floor match theory.

### Recovered Parameters

Because our dataset is synthetic, we can also compare the learned $(\mathbf{w}, b)$ directly against the true $\mathbf{w}^* = (2, -3.4)^\top$ and $b^* = 4.2$:

```python
w_error = d2l.numpy(d2l.reshape(w, w_star.shape) - w_star)
b_error = d2l.numpy(b - b_star)
print('error in w:', ', '.join(f'{e:.1e}' for e in w_error))
print('error in b:', ', '.join(f'{e:.1e}' for e in b_error))
```

Both the weights and the bias are recovered to within a thousandth, matching the statistical estimation floor $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ we found with the least-squares solver in [sec_synthetic-regression-data](synthetic-regression-data.md#sec_synthetic-regression-data).

### The Learning Rate

What happens if we choose the learning rate poorly? Let us run the exact same 10-epoch loop across four learning rates spanning three orders of magnitude, $\eta \in \{0.003, 0.03, 0.3, 3\}$, and print the final validation loss of each run (Exercise [Exercise](#ex_linear-regression-scratch-stability)):

```python
for lr in [0.003, 0.03, 0.3, 3]:
    val_loss = train(lr)[2][-1]
    print(f'lr = {lr:<6} validation loss: {val_loss:.1e}')
```

The results match our theory across the board. At $\eta = 0.003$, the error
contracts by only $0.997$ per step, leaving the loss around $2$ to $3$ after ten
epochs (right near $16.6 \times 0.997^{640} \approx 2.4$). At $\eta = 0.3$, the
model rockets down to the noise floor within the very first epoch. And at
$\eta = 3$, every update roughly doubles the error with alternating sign, quickly
overflowing to `nan`. Keep in mind that the stability ceiling of $2$ is a property
of our *data scaling*, not a universal constant of SGD: it arises because our
features have unit variance. Scaling a feature by $s > 1$ increases the loss
curvature along that weight by $s^2$ and shrinks the maximum stable learning rate
to roughly $2 / s^2$—a major practical reason why we standardize input features
before training ([sec_pandas](../chapter_preliminaries/pandas.md#sec_pandas)).

Next, [sec_oo-design](oo-design.md#sec_oo-design) packages the training
machinery we just built into reusable object-oriented classes (`Module`,
`DataModule`, and `Trainer`), and [sec_linear_concise](linear-regression-concise.md#sec_linear_concise) shows how to swap
our hand-written tensors, loss, and updater for ready-made framework components.

## Summary

A complete training loop requires only four primitives: a parameterized forward pass $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, a scalar loss $\frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$, reverse-mode automatic differentiation, and a minibatch SGD update run outside gradient recording. Because a falling loss curve alone does not prove that code is bug-free (a silent shape mismatch can still lower loss toward half the label variance), we verify our implementation quantitatively on synthetic data: the validation loss decays exponentially at the predicted rate $(1 - \eta)^{64}$ per epoch to the noise floor $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$, and the learned parameters match $(\mathbf{w}^*, b^*)$ within $O(\sigma/\sqrt{n})$. Across learning rates, small step sizes crawl slowly, moderate step sizes reach the noise floor quickly, and step sizes exceeding $2/\mu_{\max}$ overshoot the quadratic bowl and diverge.

## Exercises

1. [code] **Initialization at the extremes.** `init_params`
   draws the weights with standard deviation `sigma=0.01`. Predict whether
   training reaches the noise floor when the weights are initialized to
   exactly zero, and when `sigma=1000`. Use
   [Eq.](#eq_linreg-scratch-expected-loss) to estimate how many more epochs
   the second case needs at learning rate 0.03, then check your estimate.
   <a id="ex_linear-regression-scratch-initialization"></a>

2. [code] **Second derivatives.** Compute by hand the $3 \times 3$ Hessian of the
   minibatch loss with respect to $\boldsymbol{\theta} = (\mathbf{w}, b)$, and state which
   quantities it depends on. Then compute it with automatic differentiation via
   `torch.func.hessian` ([sec_autograd](../chapter_preliminaries/autograd.md#sec_autograd)) for one fixed minibatch of the
   synthetic data, once at initialization and once after training. Compare both
   results with your formula and with the curvature of [Eq.](#eq_linreg-scratch-expected-loss).

1. [code] **Stability and minibatch size.** ● The expected loss predicts
   that steps along its gradient diverge for $\eta > 2$. Let
   $\tilde{\mathbf{x}} = (\mathbf{x}, 1)$ be an input with a $1$ appended
   for the bias.
    1. For full-batch gradient descent, show that each step multiplies the
       difference between the parameters and the least-squares solution by
       the matrix $\mathbf{I} - \eta \mathbf{H}$, where $\mathbf{H}$ is the
       average of $\tilde{\mathbf{x}}\tilde{\mathbf{x}}^\top$ over the
       training set. Compute the eigenvalues of $\mathbf{H}$ and predict the
       largest stable learning rate.
    1. Train with minibatches of 1,000, 32, and 1 example, giving each run the
       same number of updates, say 320. For each minibatch size, find the
       largest learning rate in a grid of your choice at which the final
       training loss is below $10^{-3}$.
    1. Show that a step on a single example multiplies the component of the
       parameter error along $\tilde{\mathbf{x}}$ by
       $1 - \eta \|\tilde{\mathbf{x}}\|^2$, and use
       $\mathbb{E}\|\tilde{\mathbf{x}}\|^2 = 3$ to explain the limit you found for
       minibatches of one example.
   <a id="ex_linear-regression-scratch-stability"></a>

1. **Why reshuffle.** `minibatches` draws a fresh random order in every
   epoch. Explain which property of the minibatch gradient this
   preserves. Then construct a fixed ordering of the training set, such as
   sorting by label, under which minibatch SGD without reshuffling behaves
   differently, and describe the trajectory of $(\mathbf{w}, b)$ within an
   epoch and across epochs.
   <a id="ex_linear-regression-scratch-why-reshuffle"></a>

1. [code] **Robust losses.** ● Replace `squared_loss` with the mean
   absolute error
   `d2l.reduce_mean(d2l.abs(y_hat - d2l.reshape(y, (-1, 1))))`.
    1. Train on the synthetic data and compare the recovered
       parameters and the loss curve with those of the squared loss.
    1. Set one training label to $y^{(5)} = 10{,}000$, the corruption used in
       [subsec_linear-regression-loss-function](linear-regression.md#subsec_linear-regression-loss-function), and train with
       both losses. Record $b$ after every minibatch update, plot it
       against the iteration for both runs, and explain the pattern of the
       squared-loss curve, including what determines its final value.
    1. On the corrupted data, replace the loss with the minibatch average of
       the Huber loss

        $$l_\delta(y, y') = \begin{cases}\frac{1}{2}(y-y')^2 & \textrm{ if } |y-y'| \leq \delta \\ \delta \left(|y-y'| - \frac{\delta}{2}\right) & \textrm{ otherwise,}\end{cases}$$

        whose quadratic part matches the squared loss of this section.
        Train for $\delta \in \{1, 10, 10^2, 10^3, 10^4\}$, and plot the
        distance $|\hat{b} - b^*|$ of the learned bias from the generating
        bias $b^* = 4.2$ against $\delta$ on logarithmic axes. Explain the
        shape of the curve from the derivative of $l_\delta$ with respect
        to $y'$, and relate the result to the penalty curves
        of [Figure](linear-regression.md#fig_linreg-loss-menu).
   <a id="ex_linear-regression-scratch-robust-losses"></a>

[Discussions](https://d2l.discourse.group/t/43)
