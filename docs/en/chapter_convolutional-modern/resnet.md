<a id="sec_resnet"></a>

# Residual Networks

Up to this point on ImageNet, deeper networks consistently meant higher
accuracy, from AlexNet's 8 layers to GoogLeNet's 22, and batch normalization
([sec_batch_norm](batch-norm.md#sec_batch_norm)) seemed to clear the remaining barrier to scaling
depth even further. Naturally, one would expect stacking still more layers to
keep lowering training error, at worst until overfitting sets in. Yet when
[He et al. (2016)](../references.md#bib-He-Zhang-Ren-ea-2016) tested this intuition by training *plain*
VGG-style stacks of convolutions with batch normalization and ReLU at
increasing depths, they discovered the exact opposite. On CIFAR-10, a
56-layer plain network finished with a substantially higher *training* error
than a 20-layer network. Because it fits even the training set worse, this
*degradation problem* is not overfitting; it is an optimization failure. The
puzzle is acute: in principle, the 56-layer network could simply copy the
20-layer solution and act as the identity mapping across its remaining 36
layers, guaranteeing a training loss at least as low. Why does SGD fail to
find such a solution, and how can we redesign the building block so it does?

*Residual networks* (ResNets) resolve the paradox with a deceptively simple
reparameterization. Instead of asking each block to learn a full output
transformation from scratch, a residual block adds a learned correction to its
input—so driving the correction to zero immediately recovers the identity
mapping. That single shortcut unlocked unprecedented depth: on ImageNet, where
a 34-layer plain network trailed an 18-layer one, a 34-layer ResNet beat its
18-layer counterpart by nearly three percentage points, and 152-layer ResNets
won the 2015 ImageNet competition.

In this section, we first frame depth through nested function classes and
design the residual block. Next, we reproduce the degradation phenomenon
directly on Fashion-MNIST by training 20- and 56-layer plain and residual
networks side by side, watching degradation appear and vanish before our eyes.
We then assemble and train ResNet-18, and conclude with two influential
descendants: *ResNeXt*, which uses grouped convolutions to widen blocks at
matched cost, and *DenseNet*, which concatenates feature maps rather than
adding them.

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

## Function Classes and Depth

Consider the *function class* $\mathcal{F}$ of an architecture—the set of input--output mappings achievable as its parameters vary. When is a larger architecture $\mathcal{F}'$ guaranteed to contain a solution with training loss at least as low as the best in $\mathcal{F}$? Whenever the classes are *nested*, $\mathcal{F} \subseteq \mathcal{F}'$ ([Figure](#fig_functionclasses)). If $\mathcal{F} \not\subseteq \mathcal{F}'$, a larger class can drift away from the target $f^*$.

<a id="fig_functionclasses"></a>

![Function classes of increasing size. On the left the classes are not nested: a larger class need not contain the functions of a smaller one, and need not come closer to the target $f^*$. On the right each class contains the previous ones, so the best function available can only improve as the class grows.](../../../assets/en/img/functionclasses.svg)

**Figure.** Function classes of increasing size. On the left the classes are not nested: a larger class need not contain the functions of a smaller one, and need not come closer to the target $f^*$. On the right each class contains the previous ones, so the best function available can only improve as the class grows.

Adding a layer nests the function classes whenever the added layer can represent the identity mapping $f(\mathbf{x}) = \mathbf{x}$. A plain block $\mathbf{x} \mapsto \textrm{ReLU}(\textrm{BN}(\mathbf{W}\mathbf{x} + \mathbf{b}))$ *can* represent the identity on nonnegative inputs, so plain networks already lie in the nested right-hand panel of [Figure](#fig_functionclasses)—their degradation is not a capacity failure, but an optimization failure: SGD struggles to approximate the identity across dozens of nonlinear layers. A residual block reparameterizes the layer so the identity sits at the origin $g(\mathbf{x}) = 0$ where the residual branch weights vanish.

<a id="subsec_residual-blks"></a>

## Residual Blocks

Instead of learning a target mapping $f(\mathbf{x})$ directly, a residual block ([Figure](#fig_residual_block)) learns the *residual* $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ and adds the input back through a *shortcut* (or *skip*) connection, outputting $\mathbf{x} + g(\mathbf{x})$. Driving the block to the identity requires only zeroing out the final layer of $g$.

<a id="fig_residual_block"></a>

![A regular block (left) must learn the mapping $f(\mathbf{x})$ directly. A residual block (right) learns the residual mapping $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ and adds the input back, so the identity mapping $f(\mathbf{x}) = \mathbf{x}$ corresponds to $g(\mathbf{x}) = 0$.](../../../assets/en/img/arch-residual-concept.svg)

**Figure.** A regular block (left) must learn the mapping $f(\mathbf{x})$ directly. A residual block (right) learns the residual mapping $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ and adds the input back, so the identity mapping $f(\mathbf{x}) = \mathbf{x}$ corresponds to $g(\mathbf{x}) = 0$.

Shortcuts also change how gradients travel. For two stacked blocks $\mathbf{x}_1 = \mathbf{x}_0 + g_1(\mathbf{x}_0)$ and $\mathbf{x}_2 = \mathbf{x}_1 + g_2(\mathbf{x}_1)$, the Jacobian $\partial \mathbf{x}_2 / \partial \mathbf{x}_0 = (\mathbf{I} + \partial g_2 / \partial \mathbf{x}_1)(\mathbf{I} + \partial g_1 / \partial \mathbf{x}_0)$ expands into the identity matrix $\mathbf{I}$ plus branch terms, so loss gradients reach early blocks without multiplying through every intermediate weight matrix. (From a continuous-time viewpoint, $\mathbf{x}_{l+1} = \mathbf{x}_l + g_l(\mathbf{x}_l)$ is a unit-step Euler discretization of an ODE $\dot{\mathbf{x}} = g(\mathbf{x}, t)$, [sec_mdl-neural-odes-cnf](../chapter_mdl-dynamics/mdl-neural-odes.md#sec_mdl-neural-odes-cnf).)

It is tempting to conclude that plain networks degrade because their gradients vanish. They do not: [He et al. (2016)](../references.md#bib-He-Zhang-Ren-ea-2016) verified that batch-normalized plain networks maintain healthy gradient norms at every depth. What fails is subtler, and later studies give two complementary accounts. In a deep plain network the gradients at nearby inputs decorrelate as depth grows until they resemble white noise, which leaves SGD without a consistent direction to follow, whereas with shortcuts the correlation decays far more slowly ([Balduzzi et al. 2017](../references.md#bib-Balduzzi-Frean-Leary-ea-2017)). Seen from the weights, the loss surface of a deep plain network is rough and chaotic, while shortcuts keep it smooth around the minimizer ([Li et al. 2018](../references.md#bib-Li-Xu-Taylor-ea-2018)). The Jacobian above suggests why. Expanded over $L$ blocks, the product of factors $\mathbf{I} + \partial g_l / \partial \mathbf{x}_{l-1}$ is a sum over $2^L$ paths, and most of the gradient flows along the short ones, so a ResNet trains like an ensemble of fairly shallow networks ([Veit et al. 2016](../references.md#bib-Veit-Wilber-Belongie-2016)). Removing a single block from such an ensemble does little harm, a fact that the stochastic depth of [sec_training_recipes](training-recipes.md#sec_training_recipes) turns into a regularizer.

Concretely, ResNet's basic `Residual` block stacks two bias-free $3 \times 3$ convolutions with batch normalization and an intermediate ReLU, adds the shortcut input $\mathbf{x}$ to the second batch norm's output, and applies a final ReLU. Setting the second batch norm's $\gamma = \beta = 0$ zeroes out the branch and recovers $\textrm{ReLU}(\mathbf{x}) = \mathbf{x}$ on nonnegative inputs. Large-scale recipes use this as an initialization: they start the last $\gamma$ of every residual branch at 0, so that each block is the identity at the first step and a deep network begins training as a shallow one whose branches grow in gradually ([Goyal et al. 2017](../references.md#bib-Goyal-Dollar-Girshick-ea-2017); [He et al. 2019](../references.md#bib-He-Zhang-Zhang-ea-2019)). Our networks are shallow enough to train with the default $\gamma = 1$, which we keep. Whenever `use_1x1conv=True` or `strides != 1` changes channel width or spatial resolution, the shortcut applies a stride-matched $1 \times 1$ convolution and batch normalization so the addition is well defined.

```python
class Residual(nn.Module):  #@save
    """The Residual block of ResNet models."""
    def __init__(self, num_channels, use_1x1conv=False, strides=1):
        super().__init__()
        # No conv biases: the batch normalization after each conv removes them
        self.conv1 = nn.LazyConv2d(num_channels, kernel_size=3, padding=1,
                                   stride=strides, bias=False)
        self.conv2 = nn.LazyConv2d(num_channels, kernel_size=3, padding=1,
                                   bias=False)
        # Auto-enable 1x1 conv when downsampling so the residual shape matches.
        if use_1x1conv or strides != 1:
            self.conv3 = nn.LazyConv2d(num_channels, kernel_size=1,
                                       stride=strides, bias=False)
            self.bn3 = nn.LazyBatchNorm2d()
        else:
            self.conv3 = None
        self.bn1 = nn.LazyBatchNorm2d()
        self.bn2 = nn.LazyBatchNorm2d()

    def forward(self, X):
        Y = F.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.conv3:
            X = self.bn3(self.conv3(X))
        Y += X
        return F.relu(Y)
```

[Figure](#fig_resnet_block) diagrams both configurations; passing
`use_1x1conv=True` or setting a stride greater than 1 activates the projection
shortcut on the right.

<a id="fig_resnet_block"></a>

![The two variants of the ResNet block: with an identity shortcut when input and output shapes match (left), and with a $1 \times 1$ convolution and batch normalization on the shortcut that adjust channels and resolution so that the addition is defined (right).](../../../assets/en/img/arch-resnet-block.svg)

**Figure.** The two variants of the ResNet block: with an identity shortcut when input and output shapes match (left), and with a $1 \times 1$ convolution and batch normalization on the shortcut that adjust channels and resolution so that the addition is defined (right).

Let us verify the output shapes. With matching input and output channel counts
and stride 1, the block preserves the `(4, 3, 6, 6)` tensor shape.

```python
blk = Residual(3)
X = d2l.randn(4, 3, 6, 6)
blk(X).shape
```

Setting `num_channels=6`, `use_1x1conv=True`, and `strides=2` doubles the
channels while halving both height and width—the exact downsampling block that
opens stages 2, 3, and 4 of ResNet below.

```python
blk = Residual(6, use_1x1conv=True, strides=2)
blk(X).shape
```

<a id="subsec_plain_residual"></a>

## Plain and Residual Networks Compared

Can we reproduce the degradation problem directly on Fashion-MNIST and watch
residual shortcuts eliminate it? To run a clean controlled test, we construct
two network families that differ *solely* in the presence or absence of
shortcut connections. Adapting the CIFAR-10 design of
[He et al. (2016)](../references.md#bib-He-Zhang-Ren-ea-2016) to Fashion-MNIST's native $28 \times 28$ images
keeps deep training fast. A *plain block* mirrors `Residual` layer for layer
without the bypass addition: two $3 \times 3$ convolutions, each followed by
batch normalization and ReLU.

```python
def plain_block(num_channels, strides=1):
    """The layers of `Residual` without the shortcut."""
    return nn.Sequential(
        nn.LazyConv2d(num_channels, kernel_size=3, padding=1, stride=strides,
                      bias=False), nn.LazyBatchNorm2d(), nn.ReLU(),
        nn.LazyConv2d(num_channels, kernel_size=3, padding=1, bias=False),
        nn.LazyBatchNorm2d(), nn.ReLU())
```

Each network begins with a 16-channel $3 \times 3$ convolution, batch
normalization, and ReLU, followed by three stages of $n$ blocks with 16, 32,
and 64 channels (where the first block of stages 2 and 3 downsamples with
stride 2), and terminates in global average pooling and a linear classifier.
Counting the stem, two convolutions per block, and the linear head yields
$6n + 2$ layers in total: 20 layers for $n = 3$ and 56 layers for $n = 9$.
Passing either `plain_block` or `Residual` as `block` builds the matched pair.
As before, we initialize all weights with He initialization
([subsec_he_init](../chapter_multilayer-perceptrons/numerical-stability-and-init.md#subsec_he_init)) and train using `d2l.cosine_warmup`
([sec_alexnet](alexnet.md#sec_alexnet)) with peak learning rate 0.1—a rate that destabilized
unnormalized networks in [sec_blocks](blocks.md#sec_blocks) but trains smoothly here thanks
to batch normalization after every convolution ([sec_batch_norm](batch-norm.md#sec_batch_norm)).

```python
class DeepNet(d2l.Classifier):
    """6n + 2 layers: a 3x3 stem, three stages of n blocks, a linear head."""
    def __init__(self, block, n, lr=0.1, num_steps=2345, num_classes=10):
        super().__init__()
        self.save_hyperparameters(ignore=['block'])
        layers = [nn.LazyConv2d(16, kernel_size=3, padding=1, bias=False),
                  nn.LazyBatchNorm2d(), nn.ReLU()]
        for i, num_channels in enumerate((16, 32, 64)):
            for j in range(n):  # The first block of stages 2 and 3 downsamples
                strides = 2 if i > 0 and j == 0 else 1
                layers.append(block(num_channels, strides=strides))
        layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                   nn.LazyLinear(num_classes)]
        self.net = nn.Sequential(*layers)

    def weight_init(self, module):
        # The Trainer calls this after the first minibatch fixed the shapes
        if type(module) in (nn.Linear, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')  # He
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def configure_optimizers(self):
        optim = torch.optim.SGD(self.parameters(), lr=self.lr)
        schedule = torch.optim.lr_scheduler.LambdaLR(optim, lambda t: (
            d2l.cosine_warmup(t, self.num_steps, self.num_steps // 10)))
        return optim, schedule  # The Trainer steps it after every minibatch
```

As for LeNet in [sec_lenet](../chapter_convolutional-neural-networks/lenet.md#sec_lenet), the Trainer calls the model's
`weight_init` once the first minibatch has fixed the shapes of the lazy
layers. It applies He initialization (`kaiming_normal_`) to every
convolutional and fully connected layer, including those inside the
`Residual` blocks.

We train all four configurations (plain vs. residual at 20 and 56 layers) for
five epochs with batch size 128 and record their full training histories.

```python
data = d2l.FashionMNIST(batch_size=128)
num_steps = 5 * len(data.train_dataloader())
history = {}
for name, block in (('plain', plain_block), ('residual', Residual)):
    for n in (3, 9):
        model = DeepNet(block, n, lr=0.1, num_steps=num_steps)
        trainer = d2l.Trainer(max_epochs=5, num_gpus=1)
        trainer.board.display = False  # We plot the losses ourselves
        trainer.fit(model, data)
        history[f'{name}, {6 * n + 2} layers'] = trainer.history
```

Let us overlay all four training loss curves on a logarithmic y-axis (blue for
20 layers, red for 56 layers; dashed for plain networks, solid for residual
networks).

```python
d2l.plot(list(range(1, 6)), [h['train_loss'] for h in history.values()],
         'epoch', 'training loss', legend=list(history), yscale='log',
         fmts=('b--', 'r--', 'b-', 'r-'))
```

We also inspect the final epoch's `train_loss` and `val_acc` recorded in
`history` for all four 20- and 56-layer configurations.

```python
{name: (round(h['train_loss'][-1], 3), round(h['val_acc'][-1], 3))
 for name, h in history.items()}  # Training loss, validation accuracy
```

The degradation phenomenon appears unmistakably in the plain networks. The
56-layer plain network finishes with a training loss around 0.25--0.30, higher
than the 20-layer plain network's ~0.20, and sits strictly *above* the
shallower curve at every single epoch. Because its training loss is worse,
overfitting is ruled out. Turning on residual shortcuts flips the ordering
completely: the 56-layer residual network drops to roughly 0.15--0.17,
outperforming both 20-layer networks (which end near 0.19 with or without
shortcuts). At 20 layers, shortcuts barely register; at 56 layers, they
determine whether 36 additional layers hinder optimization or improve it.
Since these four runs vary only depth and shortcut connections, the shortcut
is unambiguously responsible. Validation accuracy mirrors the pattern more
gently: the 56-layer plain network trails at 88--90%, while the other three
cluster tightly around 90.5--91.5% after five epochs.

## ResNet-18

### Stem, Stages, and Head

At full ImageNet scale, ResNet adopts the stem--body--head architecture
established by GoogLeNet ([sec_googlenet](blocks.md#sec_googlenet)). Its *stem* opens with a
64-channel $7 \times 7$ convolution of stride 2, batch normalization, ReLU,
and $3 \times 3$ max-pooling of stride 2, cutting spatial dimensions fourfold
right away. Below, `ResNet.stem` builds this entry module.

```python
class ResNet(d2l.Classifier):
    def stem(self):
        return nn.Sequential(
            nn.LazyConv2d(64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.LazyBatchNorm2d(), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

    weight_init = DeepNet.weight_init  # He initialization
```

The *body* consists of four *stages*, each stacking `num_residuals` residual
blocks at a fixed channel width. Because the stem has already downsampled the
input fourfold, stage 1 keeps its resolution and 64 channels intact; every
subsequent stage opens with a stride-2 projection block that halves height and
width while doubling channel count. The `stage` method constructs one such
stage.

```python
@d2l.add_to_class(ResNet)
def stage(self, num_residuals, num_channels, first_block=False):
    blk = []
    for i in range(num_residuals):
        if i == 0 and not first_block:
            blk.append(Residual(num_channels, use_1x1conv=True, strides=2))
        else:
            blk.append(Residual(num_channels))
    return nn.Sequential(*blk)
```

Rounding out the model, the *head* follows NiN and GoogLeNet: global average
pooling followed by a single linear classifier layer. Just like `VGG`, the
`arch` argument specifies `(num_residuals, num_channels)` for each stage, all
convolutional and linear weights use He initialization, and the lone bias in
the output layer starts at zero.

```python
@d2l.add_to_class(ResNet)
def __init__(self, arch, lr=0.1, num_steps=4690, num_classes=10):
    super(ResNet, self).__init__()
    self.save_hyperparameters()
    self.net = nn.Sequential(self.stem())
    for i, b in enumerate(arch):
        self.net.add_module(f'stage{i+1}', self.stage(*b, first_block=(i==0)))
    self.net.add_module('head', nn.Sequential(
        nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
        nn.LazyLinear(num_classes)))
```

Placing two residual blocks in each of the four stages yields *ResNet-18*:
four stages $\times$ four $3 \times 3$ convolutions (excluding the $1 \times 1$
shortcut projections) plus the $7 \times 7$ stem convolution and the final
linear layer add up to 18 parameterized layers. ResNet-34 uses `(3, 4, 6, 3)`
blocks per stage, while deeper members (ResNet-50, -101, and -152) swap in
three-layer *bottleneck* blocks ($1 \times 1 \to 3 \times 3 \to 1 \times 1$),
which coincide with the single-group case of the ResNeXt block introduced
below. [Figure](#fig_resnet18) diagrams ResNet-18 end to end.

<a id="fig_resnet18"></a>

![ResNet-18: a $7\times 7$ convolutional stem, four stages of two residual blocks each, where the first block of stages 2, 3, and 4 halves the resolution and doubles the channels, and a head of global average pooling and one fully connected layer. Shapes are those of a $96 \times 96$ input.](../../../assets/en/img/arch-resnet18.svg)

**Figure.** ResNet-18: a $7\times 7$ convolutional stem, four stages of two residual blocks each, where the first block of stages 2, 3, and 4 halves the resolution and doubles the channels, and a head of global average pooling and one fully connected layer. Shapes are those of a $96 \times 96$ input.

```python
class ResNet18(ResNet):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__(((2, 64), (2, 128), (2, 256), (2, 512)),
                         lr, num_steps, num_classes)
```

Let us trace the tensor shapes of a single-channel $96 \times 96$ image
through ResNet-18 as resolution steps down and channel width expands toward
global average pooling.

```python
ResNet18().layer_summary((1, 1, 96, 96))
```

### Training

To train `ResNet18`, we first attach `DeepNet`'s cosine warmup SGD schedule via
`configure_optimizers`.

```python
ResNet.configure_optimizers = DeepNet.configure_optimizers  # Same schedule
```

We now fit `ResNet18` on Fashion-MNIST resized to $96 \times 96$ for 10 epochs
with batch size 128 and peak learning rate `lr=0.1`.

```python
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
model = ResNet18(lr=0.1, num_steps=10 * len(data.train_dataloader()))
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
```

Reading the final entry of `trainer.history['val_acc']` gives the validation
accuracy at the end of the 10-epoch cosine schedule.

```python
round(trainer.history['val_acc'][-1], 3)  # Validation accuracy after 10 epochs
```

After 10 epochs, ResNet-18 reaches roughly 93% validation accuracy (varying by
less than a point across the final three epochs)—matching the quarter-width
VGG from [sec_blocks](blocks.md#sec_blocks) with only a quarter as many parameters and at
$96 \times 96$ instead of $224 \times 224$ pixels. As always, we should be
careful not to over-interpret a single cross-family comparison where
architecture, normalization, and input resolution all changed together; the
clean proof of the residual connection's value lives in the paired 20- vs.
56-layer experiment of [subsec_plain_residual](#subsec_plain_residual).

Notice also a classic sign of overfitting: ResNet-18 drives training loss
below 0.01 while validation loss plateaus around 0.27 after the first few
epochs. With 11.2 million parameters trained on 60,000 grayscale garments,
memorizing the training set is easy; closing that generalization gap requires
stronger data augmentation and regularization, which we tackle systematically
in [sec_training_recipes](training-recipes.md#sec_training_recipes).

## ResNeXt and DenseNet

Residual connections specify *how* a block forwards its input—by adding it to
the block's learned transformation. Two prominent successors preserve the
spirit of shortcut wiring while modifying the block itself: *ResNeXt*
redesigns the block's internal convolutions to increase channel width without
raising compute, while *DenseNet* replaces additive shortcuts with channel
concatenation. We will revisit the ResNeXt block when exploring systematic
network design spaces in [sec_cnn-design](cnn-design.md#sec_cnn-design).

<a id="subsec_resnext"></a>

### ResNeXt

Wider layers learn richer representations, yet the cost of a standard
convolution mapping $c_\textrm{i}$ channels to $c_\textrm{o}$ channels grows
with $c_\textrm{i} c_\textrm{o}$ ([sec_channels](../chapter_convolutional-neural-networks/channels.md#sec_channels)), so doubling width
quadruples both weights and arithmetic. *ResNeXt*
([Xie et al. 2017](../references.md#bib-Xie-Girshick-Dollar-ea-2017)) adapts GoogLeNet's multi-branch Inception
idea ([sec_googlenet](blocks.md#sec_googlenet)) into a completely uniform structure where every
branch has the exact same topology.

Specifically, a *grouped convolution* divides the $c_\textrm{i}$ input
channels into $g$ disjoint groups of $c_\textrm{i}/g$ channels and convolves
each group independently into $c_\textrm{o}/g$ output channels (assuming $g$
divides both $c_\textrm{i}$ and $c_\textrm{o}$). Each group requires a kernel
of size $(c_\textrm{i}/g) \times (c_\textrm{o}/g) \times k \times k$, reducing
total parameters and multiply-adds across all $g$ groups by a factor of $g$,
from $c_\textrm{i} c_\textrm{o} k^2$ down to $c_\textrm{i} c_\textrm{o} k^2 / g$.
(In practice, wall-clock speedup is typically less than $g$ because memory
traffic does not shrink at the same rate as arithmetic, a distinction we
examine in [sec_efficient_cnns](efficient-convnets.md#sec_efficient_cnns).) Historically, grouped convolutions
made their debut in AlexNet ([Krizhevsky et al. 2012](../references.md#bib-Krizhevsky-Sutskever-Hinton-2012)), which
partitioned three of its five convolutional layers into two groups to fit
across two GPUs.

Because independent groups cannot exchange information on their own, the
ResNeXt block ([Figure](#fig_resnext_block)) sandwiches a grouped $3 \times 3$
convolution between two dense $1 \times 1$ convolutions: the first projects
$c$ input channels to $b$ *bottleneck* channels, and the second projects back
to $c$ channels, mixing across all groups. The two $1 \times 1$ layers use
$2cb$ weights and the grouped $3 \times 3$ layer uses $9b^2/g$. When
downsampling, the stride-2 step sits on the $3 \times 3$ convolution rather
than the first $1 \times 1$ projection, and the shortcut matches `Residual`.

To see what "wider at matched cost" looks like numerically, compare a standard
ResNet-50 bottleneck block ($c = 256$, $b = 64$, $g = 1$), which uses
$2 \cdot 256 \cdot 64 + 9 \cdot 64^2 = 69{,}632$ weights, against the ResNeXt
block in [Figure](#fig_resnext_block) ($b = 128$, $g = 32$), which uses
$2 \cdot 256 \cdot 128 + 9 \cdot 128^2/32 = 70{,}144$ weights—doubling the
internal bottleneck width for less than 1% extra weights. On ImageNet, this
simple trade drops ResNet-50's top-1 error from 23.9% to 22.2%
([Xie et al. 2017](../references.md#bib-Xie-Girshick-Dollar-ea-2017)).

<a id="fig_resnext_block"></a>

![The ResNeXt block: a grouped $3 \times 3$ convolution with $\mathit{g}$ groups between two $1 \times 1$ convolutions that mix information across the groups. The block shown has $\mathit{c} = 256$ channels, $\mathit{b} = 128$ bottleneck channels, and $\mathit{g} = 32$ groups of four channels.](../../../assets/en/img/arch-resnext-block.svg)

**Figure.** The ResNeXt block: a grouped $3 \times 3$ convolution with $\mathit{g}$ groups between two $1 \times 1$ convolutions that mix information across the groups. The block shown has $\mathit{c} = 256$ channels, $\mathit{b} = 128$ bottleneck channels, and $\mathit{g} = 32$ groups of four channels.

Below, `ResNeXtBlock` accepts the output width `num_channels` ($c$), the group
count `groups` ($g$), and the bottleneck ratio `bot_mul` ($b/c$). Just as in
`Residual`, passing `strides=2` halves height and width and automatically
enables the $1 \times 1$ shortcut projection.

```python
class ResNeXtBlock(nn.Module):  #@save
    """The ResNeXt block."""
    def __init__(self, num_channels, groups, bot_mul, use_1x1conv=False,
                 strides=1):
        super().__init__()
        bot_channels = int(round(num_channels * bot_mul))
        # No conv biases: the batch normalization after each conv removes them
        self.conv1 = nn.LazyConv2d(bot_channels, kernel_size=1, stride=1,
                                   bias=False)
        self.conv2 = nn.LazyConv2d(bot_channels, kernel_size=3,
                                   stride=strides, padding=1,
                                   groups=groups, bias=False)
        self.conv3 = nn.LazyConv2d(num_channels, kernel_size=1, stride=1,
                                   bias=False)
        self.bn1 = nn.LazyBatchNorm2d()
        self.bn2 = nn.LazyBatchNorm2d()
        self.bn3 = nn.LazyBatchNorm2d()
        # Auto-enable 1x1 conv when downsampling so the residual shape matches.
        if use_1x1conv or strides != 1:
            self.conv4 = nn.LazyConv2d(num_channels, kernel_size=1,
                                       stride=strides, bias=False)
            self.bn4 = nn.LazyBatchNorm2d()
        else:
            self.conv4 = None

    def forward(self, X):
        Y = F.relu(self.bn1(self.conv1(X)))
        Y = F.relu(self.bn2(self.conv2(Y)))
        Y = self.bn3(self.conv3(Y))
        if self.conv4:
            X = self.bn4(self.conv4(X))
        return F.relu(Y + X)
```

Let us check that a 32-channel block with 16 groups and `bot_mul=1` preserves
its input tensor shape.

```python
blk = ResNeXtBlock(32, 16, 1)
X = d2l.randn(4, 32, 96, 96)
blk(X).shape
```

<a id="sec_densenet"></a>

### DenseNet

Whereas a residual block sums its output into its input
($\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$), keeping channel
width fixed and blending old and new features together, *DenseNet* (dense
convolutional network) ([Huang et al. 2017](../references.md#bib-Huang-Liu-Van-Der-Maaten-ea-2017)) instead
*concatenates* each layer's output onto its input along the channel dimension:

$$
\mathbf{x}_k = \left[\mathbf{x}_{k-1}, f_k(\mathbf{x}_{k-1})\right],
$$

where $[\cdot, \cdot]$ denotes channel-wise concatenation. Nothing is ever
overwritten: $\mathbf{x}_k$ preserves the original block input together with
the outputs of all $k$ preceding layers, directly connecting every layer to
every earlier layer in the block. [Figure](#fig_densenet_block) illustrates a
two-layer dense block.

<a id="fig_densenet_block"></a>

![A dense block with two layers and growth rate 32. Each layer appends its 32 output channels to its input, so a 64-channel input grows to 96 and then 128 channels, and every layer sees the outputs of all layers before it.](../../../assets/en/img/arch-densenet-block.svg)

**Figure.** A dense block with two layers and growth rate 32. Each layer appends its 32 output channels to its input, so a 64-channel input grows to 96 and then 128 channels, and every layer sees the outputs of all layers before it.

Inside a dense block, each convolution adopts the pre-activation ordering
(batch normalization $\to$ ReLU $\to$ bias-free convolution), explored for
ResNet in the exercises below. The number of new channels appended by each
layer (32 in [Figure](#fig_densenet_block)) is called the *growth rate*.
Because channel width grows linearly inside every dense block, DenseNet
inserts a *transition layer* between consecutive blocks—applying a
$1 \times 1$ convolution to compress channel count and stride-2 average
pooling to halve height and width. A complete DenseNet stacks four dense
blocks separated by transition layers, mirroring ResNet-18's four stages
(problem [Exercise](#ex_resnet-densenet) walks through building and training one).

DenseNet matched ResNet's ImageNet accuracy using fewer parameters, a win its
authors credited to extensive feature reuse. Its practical drawback, however,
is activation memory. Even though the number of *distinct* feature maps grows
linearly with block depth, a straightforward implementation allocates a fresh,
wider concatenated tensor (and its normalized copy) at every layer and caches
them for backpropagation, causing memory usage to scale *quadratically* with
depth unless specialized implementations recompute intermediate tensors during
the backward pass ([Pleiss et al. 2017](../references.md#bib-pleiss2017memory)). Additive residual shortcuts avoid
this memory overhead entirely—one key reason why additive skip connections
became the universal default across deep learning.

Concatenative skip connections nonetheless remain central in one major
architectural family: the *U-Net* ([Ronneberger et al. 2015](../references.md#bib-Ronneberger-Fischer-Brox-2015)) for
image segmentation, which downsamples an image stage by stage and then
upsamples back to full resolution, concatenating each upsampled feature map
with the matching high-resolution map from the encoder path. Because
concatenation happens only once per spatial scale rather than at every layer,
memory stays modest; the same U-Net backbone later powered modern image
diffusion models ([sec_diffusion-images](../chapter_diffusion-models/image-diffusion.md#sec_diffusion-images)).

## Summary

Surprisingly, stacking more layers in a plain batch-normalized network can
*increase* training loss relative to a shallower model, even though the deeper
architecture's function class strictly contains the shallower one. Residual
blocks resolve this degradation problem by learning an additive correction
$\mathbf{x} + g(\mathbf{x})$: the identity mapping now sits at $g = 0$, and
the shortcut keeps gradients coherent and the loss surface smooth as depth
grows. On Fashion-MNIST,
a 56-layer plain network trains worse than a 20-layer one, whereas with
residual shortcuts the 56-layer model trains better. Arranged into four stages
with batch normalization, residual blocks yield ResNet-18 (~93% validation
accuracy on Fashion-MNIST in 10 epochs) and scale cleanly past 150 layers.
ResNeXt widens bottleneck blocks at matched cost via grouped convolutions,
while DenseNet trades additive shortcuts for feature concatenation at higher
memory cost. Residual connections have since become an indispensable backbone
of nearly every modern architecture, including the Transformers of
[chap_transformers](../chapter_transformers/index.md#chap_transformers).

## Exercises

1. **Inception versus residual blocks.** In GoogLeNet's `arch` ([sec_googlenet](blocks.md#sec_googlenet)), the second block of the middle stage has branch widths $c_1 = 160$, $c_2 = (112, 224)$, $c_3 = (24, 64)$, and $c_4 = 64$, mapping 512 input channels to 512 output channels. Compare it with a 512-channel `Residual` block with an identity shortcut:
    1. Count the convolutional weights and multiply-adds per output pixel of both blocks (ignoring biases and batch-norm parameters).
    1. A `Residual` block whose branch outputs zero computes the identity on nonnegative inputs (which hold whenever the block follows a ReLU); check what `bn2` outputs in training and prediction modes when `conv2` is zeroed, and state which `bn2` parameters make the block the exact identity in both modes. Can any choice of parameters make the four-branch Inception block compute the identity on nonnegative inputs?

1. **Pre-activation ordering.** [He et al. (2016)](../references.md#bib-He-Zhang-Ren-ea-2016-1) moved batch normalization and ReLU *in front* of each convolution ($\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}$) and removed the post-addition ReLU, so each block computes $\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$ with an untouched identity highway (the same ordering used inside DenseNet blocks in [sec_densenet](#sec_densenet)).
    1. For $K$ stacked pre-activation blocks, express $\mathbf{x}_K$ in terms of $\mathbf{x}_0$ and the branch outputs, and show that the Jacobian $\partial \mathbf{x}_K / \partial \mathbf{x}_0$ contains the exact identity matrix $\mathbf{I}$ as an additive term.
    1. For $K$ standard post-activation `Residual` blocks (each applying a ReLU after the addition), what factor replaces $\mathbf{I}$ in $\partial \mathbf{x}_K / \partial \mathbf{x}_0$?

1. [code] **Gradients of plain networks.** ● [He et al. (2016)](../references.md#bib-He-Zhang-Ren-ea-2016) noted that batch-normalized plain networks do not suffer from vanishing gradients despite degrading with depth. Verify this on the four 20- and 56-layer networks of [subsec_plain_residual](#subsec_plain_residual):
    1. At initialization and after 1 epoch of training, compute the loss gradient on one minibatch and plot the Frobenius norm of each convolutional layer's weight gradient against its layer index for all four networks. Do the 56-layer plain network's gradients vanish toward the input?
    1. Train the 56-layer plain network for 20 epochs instead of 5. Does its training loss catch up with the 20-layer plain network?

1. [code] **ResNet-34 and ResNet-50 bottlenecks.** ● Table 1 of [He et al. (2016)](../references.md#bib-He-Zhang-Ren-ea-2016) defines ResNet-18 through ResNet-152 by stage depths and block type.
    1. Build ResNet-34 (`arch=((3, 64), (4, 128), (6, 256), (3, 512))`) using `ResNet` and compare its parameter count with `ResNet18`.
    1. ResNet-50 replaces the two-layer `Residual` block with a three-layer bottleneck block ($1 \times 1$ reducing width $4\times$, $3 \times 3$, and $1 \times 1$ restoring width—implemented by `ResNeXtBlock` with `groups=1, bot_mul=0.25`) at $4\times$ wider stage outputs `(256, 512, 1024, 2048)`. Compare the parameter count and multiply-adds of one ResNet-50 bottleneck block of width $4c$ against one ResNet-34 `Residual` block of width $c$, then override `stage` in a subclass of `ResNet` to build ResNet-50 and verify its total parameter count.

1. [code] **ResNet-D downsampling shortcut.** In a stride-2 `Residual` block, the $1 \times 1$ stride-2 shortcut convolution samples only one of every four spatial positions, discarding the other three. [He et al. (2019)](../references.md#bib-He-Zhang-Zhang-ea-2019) replace it with $2 \times 2$ stride-2 average pooling followed by a stride-1 $1 \times 1$ convolution and batch normalization. Implement this ResNet-D shortcut in a subclass of `Residual`, confirm that it leaves output shapes and parameter counts unchanged, and compare its 10-epoch Fashion-MNIST validation accuracy against `ResNet18` across several runs.

1. [code] **Pre-activation ResNet-18.** ● Implement the pre-activation block of [He et al. (2016)](../references.md#bib-He-Zhang-Ren-ea-2016-1) as a variant of `Residual`, override `stage` in a subclass of `ResNet` to stack it, and compare its training curve against `ResNet18`.

1. [code] **DenseNet.** ● Build and train the DenseNet of [sec_densenet](#sec_densenet), then account for its parameters and activation memory.
    1. Implement a `DenseBlock` that applies `num_convs` units of $(\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}_{3\times 3}\text{ without bias})$ and concatenates each output of `growth_rate` channels to its input along the channel axis, together with a transition layer $(\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}_{1\times 1}\text{ without bias} \to \textrm{AvgPool}_{2\times 2, s=2})$. Check on a 3-channel input that a dense block with 2 convolutions and growth rate 10 returns $3 + 10 + 10 = 23$ channels, and a transition layer with 10 channels reduces them to 10 while halving height and width.
    1. Assemble a DenseNet from `ResNet`'s stem, four dense blocks of 4 convolutions each with growth rate 32, transition layers that halve channels between consecutive dense blocks, and $\textrm{BN} \to \textrm{ReLU}$ before `ResNet`'s head. Train it on $96 \times 96$ Fashion-MNIST and compare its parameter count, validation accuracy, and time per epoch with `ResNet18`.
    1. Consider a dense block whose $n$ convolutions each emit $r$ channels on a $c$-channel input, versus $n$ `Residual` blocks of constant width $c$. In a naive implementation that keeps every concatenated input tensor for the backward pass, how many channels does the $i$-th convolution consume, and what is their sum over $i = 1, \ldots, n$? Compare this sum with the $2nc$ channels kept by $n$ residual blocks and the $c + nr$ distinct channels stored by [Pleiss et al. (2017)](../references.md#bib-pleiss2017memory) for $c = 64, r = 32, n = 6$.
   <a id="ex_resnet-densenet"></a>

[Discussions](https://d2l.discourse.group/t/86)
