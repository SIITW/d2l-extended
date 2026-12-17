<a id="sec_lenet"></a>

# LeNet

We now have all the building blocks of a convolutional neural network in hand:
convolutional layers ([sec_conv_layer](conv-layer.md#sec_conv_layer)), padding and stride
([sec_padding](padding-and-strides.md#sec_padding)), multiple channels ([sec_channels](channels.md#sec_channels)), and
pooling ([sec_pooling](pooling.md#sec_pooling)). It is time to assemble them into a complete
image classifier and put our earlier arguments to the test: does respecting
two-dimensional spatial structure actually outperform a standard MLP?

Our baseline is the MLP from [sec_mlp-implementation](../chapter_multilayer-perceptrons/mlp-implementation.md#sec_mlp-implementation), which reaches
roughly 87% validation accuracy on Fashion-MNIST after 30 epochs. Whereas the
MLP flattens each image into 784 unordered numbers ([sec_why-conv](why-conv.md#sec_why-conv)),
a CNN preserves the pixel grid and applies shared local kernels across every
spatial position. To compare the two architectures fairly, we train our CNN
with the same cross-entropy loss, SGD optimizer, and 30-epoch budget. Because
a single accuracy number never tells the whole story, we will also inspect
the filters learned by the first convolutional layer and run a controlled
experiment on pixel-shuffled images to verify where the CNN's advantage
originates.

The architecture we implement is *LeNet*, named after Yann LeCun, who
developed it with colleagues at AT&T Bell Labs to recognize handwritten digits
([LeCun et al. 1998](../references.md#bib-LeCun-Bottou-Bengio-ea-1998)). It marked the culmination of a decade of
research that began with one of the earliest end-to-end convolutional networks
trained by backpropagation ([LeCun et al. 1989](../references.md#bib-LeCun-Boser-Denker-ea-1989)). By 1998,
LeNet-5 achieved error rates below 1% on handwritten digits, rivaling the
support vector machines that dominated machine learning at the time, and
variants of it were deployed commercially to read handwritten amounts on bank
checks and ATM deposits. LeNet provided early, compelling proof that an
end-to-end learned network could replace carefully hand-engineered vision
pipelines.

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

## The LeNet Architecture

At a high level, LeNet divides cleanly into two stages, illustrated in
[img_lenet](#img_lenet): a *convolutional encoder* built from two convolutional
blocks, followed by a *dense classification head* consisting of three fully
connected layers.

<a id="img_lenet"></a>

![Data flow in LeNet on one $28\times28$ Fashion-MNIST image, with the feature maps drawn to scale. Each shaded window produces the dark unit it points to in the next layer. The three fully connected layers have 120, 84, and 10 outputs.](../../../assets/en/img/lenet.svg)

**Figure.** Data flow in LeNet on one $28\times28$ Fashion-MNIST image, with the feature maps drawn to scale. Each shaded window produces the dark unit it points to in the next layer. The three fully connected layers have 120, 84, and 10 outputs.

Each convolutional block pairs a $5\times5$ convolutional layer and a sigmoid
activation with a $2\times2$ average-pooling layer of stride 2. The first
convolutional layer outputs 6 channels and the second outputs 16.

The encoder output has channels-first shape `(batch_size, channels, height, width)`.

To connect the convolutional encoder to the dense block, we flatten each
example's spatial feature maps into a single vector, producing a
two-dimensional matrix with one row per minibatch example. Three fully
connected layers then project this vector through 120 and 84 hidden units to
10 output logits, one per class, just as in softmax regression.

Note that this is the standard pedagogical version of LeNet-5 rather than a
bit-for-bit historical replica. It preserves the 1998 network's alternating
convolutions and pooling as well as its layer widths (6, 16, 120, and 84),
while simplifying legacy details that are rarely used today (such as a scaled
$\tanh$ activation, learnable pooling scales and biases, sparse channel wiring
between the two convolutions, and radial-basis-function output units). One
historical detail does remain visible in our code: the original LeNet-5 took
$32\times32$ inputs. MNIST digits are $28\times28$, and the 1998 paper
surrounded them with two background pixels on every side so that strokes near
the edge of a digit fall inside the receptive fields of the top feature
detectors. Two pixels of padding in our first convolutional layer do the same
job, and the first $5\times5$ convolution again produces a $28\times28$
output.

Before defining the network, we write `init_cnn` to initialize all
convolutional and linear weights with Xavier uniform initialization
([subsec_xavier](../chapter_multilayer-perceptrons/numerical-stability-and-init.md#subsec_xavier)).

```python
def init_cnn(module):  #@save
    """Initialize weights for CNNs."""
    if type(module) == nn.Linear or type(module) == nn.Conv2d:
        nn.init.xavier_uniform_(module.weight)
```

With modern deep learning frameworks, assembling `LeNet` requires only a single
`Sequential` block `self.net` that chains the two convolutional--pooling stages
with the three fully connected layers, setting all biases to zero.

```python
class LeNet(d2l.Classifier):  #@save
    """The layout of LeNet-5, with sigmoid activations and average pooling."""
    def __init__(self, lr=0.1, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(
            nn.LazyConv2d(6, kernel_size=5, padding=2), nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.LazyConv2d(16, kernel_size=5), nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.LazyLinear(120), nn.Sigmoid(),
            nn.LazyLinear(84), nn.Sigmoid(),
            nn.LazyLinear(num_classes))

    def weight_init(self, module):
        # The Trainer calls this after the first minibatch fixed the shapes
        init_cnn(module)  # Xavier-uniform weights
        if type(module) in (nn.Linear, nn.Conv2d) and module.bias is not None:
            nn.init.zeros_(module.bias)
```

## Layer Shapes

Because a single mismatched padding value or a forgotten flatten layer shifts
every downstream tensor shape, it is good practice to verify intermediate
shapes before starting training. [img_lenet_vert](#img_lenet_vert) diagrams LeNet in
compressed notation alongside the expected tensor shape at each boundary. To
check that our implementation matches this diagram, we pass a single-channel
$28 \times 28$ dummy tensor through the model and print the output shape after
each layer. We package this diagnostic as a `layer_summary` method on
`d2l.Classifier` so that we can reuse it for deeper architectures in the next
chapter.

<a id="img_lenet_vert"></a>

![Compressed notation for LeNet. Beside each arrow is the shape of the tensor it carries, as channels@height×width.](../../../assets/en/img/lenet-vert.svg)

**Figure.** Compressed notation for LeNet. Beside each arrow is the shape of the tensor it carries, as channels@height×width.

```python
@d2l.add_to_class(d2l.Classifier)  #@save
def layer_summary(self, X_shape):
    X = d2l.randn(*X_shape)
    for layer in self.net:
        X = layer(X)
        name = getattr(layer, '__name__', type(layer).__name__)
        print(f'{name:<22} {tuple(X.shape)}')

model = LeNet()
model.layer_summary((1, 1, 28, 28))
```

The printed shapes match [img_lenet_vert](#img_lenet_vert) exactly and follow our
output-shape rules from [sec_padding](padding-and-strides.md#sec_padding). An unpadded $5\times5$ kernel
reduces height and width by 4: our first convolutional layer adds 2 pixels of
padding per side to preserve the $28\times28$ resolution, whereas the second
uses no padding and shrinks $14\times14$ to $10\times10$. Each $2\times2$
average-pooling layer halves both spatial dimensions ($28 \to 14$ and
$10 \to 5$). Meanwhile, channel depth expands from 1 to 6 to 16 as the encoder
trades spatial resolution for richer feature representations. Flattening the
final $16 \times 5 \times 5$ tensor yields a 400-dimensional vector, which the
dense block progressively compresses down to 10 class logits.

## Parameters and Multiply-Adds

With every layer's output shape verified, we can tally both parameter memory
and arithmetic cost. Recall from [subsec_multi-output-channels](channels.md#subsec_multi-output-channels) that a
convolutional layer with $c_\textrm{i}$ input channels, $c_\textrm{o}$ output
channels, and a $k\times k$ kernel stores $c_\textrm{i} c_\textrm{o} k^2$
weights plus $c_\textrm{o}$ biases, and reuses every weight once per output
spatial location. By contrast, a fully connected layer uses each weight only
once per example. [Table](#tab_lenet_cost) breaks down these figures across
LeNet.

<a id="tab_lenet_cost"></a>

**Table.** Parameters and multiply-adds per example of the layers of LeNet. Pooling and activation layers have no parameters.

| layer | output | parameters | multiply-adds |
|:--|:--|--:|--:|
| $5\times5$ convolution, 1 to 6 channels | 6@28×28 | $150 + 6 = 156$ | $150 \times 784 = 117{,}600$ |
| $5\times5$ convolution, 6 to 16 channels | 16@10×10 | $2{,}400 + 16 = 2{,}416$ | $2{,}400 \times 100 = 240{,}000$ |
| fully connected, 400 to 120 | 120 | $48{,}000 + 120 = 48{,}120$ | $48{,}000$ |
| fully connected, 120 to 84 | 84 | $10{,}080 + 84 = 10{,}164$ | $10{,}080$ |
| fully connected, 84 to 10 | 10 | $840 + 10 = 850$ | $840$ |
| total | | $61{,}706$ | $416{,}520$ |

The breakdown highlights a striking division between memory and computation
that recurs throughout CNN design. The two convolutional layers account for
just 4% of LeNet's parameters yet perform 86% of its multiply-adds, because
every kernel weight is evaluated across an entire spatial grid. Conversely,
the first fully connected layer alone holds 78% of the parameters while
contributing only 12% of the arithmetic. Compared with our earlier Fashion-MNIST
MLP (203,530 parameters and roughly 203,000 multiply-adds per image), LeNet
uses fewer than a third as many parameters while performing roughly twice as
much computation.

## Training

Just as with the MLP, we train LeNet by minimizing cross-entropy loss with
minibatch SGD for 30 epochs, using a minibatch size of 128 (half the MLP's
256). One hyperparameter, however, must change substantially: the learning
rate. Because the derivative of the sigmoid activation never exceeds $1/4$
([subsec_activation-functions](../chapter_multilayer-perceptrons/mlp.md#subsec_activation-functions)), gradients flowing back to the first
convolutional layer are attenuated by four successive sigmoids. At the MLP's
learning rate of 0.1, training crawls: validation accuracy lingers near chance
for the first two to four epochs and climbs only to about 73% after 10 epochs.
We therefore raise the learning rate to 2.0 (an empirically tuned factor of
twenty, reflecting the smaller gradient scale).

As in [subsec_device_aware_trainer](../chapter_builders-guide/gpus-devices-memory.md#subsec_device_aware_trainer), `d2l.Trainer` automatically
dispatches training to a GPU when one is available.

```python
trainer = d2l.Trainer(max_epochs=30, num_gpus=1)
data = d2l.FashionMNIST(batch_size=128)
model = LeNet(lr=2.0)
trainer.fit(model, data)
```

After 30 epochs, LeNet achieves roughly 88--90% validation accuracy,
improving on the MLP's ~87% despite having less than a third as many
parameters.

Look closely at the beginning of the training curve, too. Depending purely on
the random initialization, accuracy sometimes climbs immediately, while in
other runs it hovers at chance (10%) with the loss pinned near
$\ln 10 \approx 2.3$ for a few epochs before suddenly taking off. During that
initial plateau, the network predicts nearly identical uniform probabilities
for every image: after passing through four sigmoid layers, input-dependent
variations in the logits are initially too tiny to separate the classes. We
quantify this vanishing-signal effect in an exercise below, and we will see
the same plateau resurface in our pixel-shuffling experiment.

### The Learned Features

For softmax regression, we could visualize each class's weights directly as a
$28\times28$ template image ([sec_softmax_scratch](../chapter_linear-classification/softmax-regression-scratch.md#sec_softmax_scratch)), and similarly
each hidden unit of an MLP weighted fixed pixel locations
([sec_mlp-implementation](../chapter_multilayer-perceptrons/mlp-implementation.md#sec_mlp-implementation)). A convolutional kernel, by contrast, is
not tied to any particular pixel: it is just a $5\times5$ patch of weights that
is hard to interpret in isolation. To understand what the first convolutional
layer has discovered, we first pull one sneaker (class 7) and one shirt
(class 6) from a validation minibatch into a two-image tensor `X`.

```python
X, y = trainer.prepare_batch(next(iter(data.val_dataloader())))
labels = d2l.numpy(y)
X = d2l.stack([X[int(np.argmax(labels == c))] for c in (7, 6)], 0)
```

Next, we pass `X` through the first convolutional layer and its sigmoid
activation to extract the six $28 \times 28$ feature `maps` alongside the
learned $5 \times 5$ `kernels`.

```python
maps = model.net[1](model.net[0](X))  # The first convolution and its sigmoid
images, maps = d2l.numpy(X[:, 0]), d2l.numpy(maps)
kernels = d2l.numpy(model.net[0].weight[:, 0])  # Six 5x5 kernels
```

We can now display the six `kernels` on the top row above the input `images`
and their six post-sigmoid feature `maps`, scaling each panel independently
from its minimum (black) to its maximum (white).

```python
names = data.text_labels([7, 6])
axes = d2l.show_images(
    [kernels[0], *kernels, images[0], *maps[0], images[1], *maps[1]], 3, 7,
    titles=['', *[f'channel {c}' for c in range(1, 7)],
            names[0], *[''] * 6, names[1], *[''] * 6], cmap='gray')
axes[0].set_visible(False)  # No kernel above the input images
```

Across training runs, two distinct families of feature maps consistently
emerge. Some channels act as local brightness or foreground detectors,
reproducing the filled silhouette of the garment (either bright on dark or
inverted). The remaining channels light up selectively along the garment's
contours, especially its left or right boundaries. Examining their $5\times5$
kernels reveals how they do it: bright columns paired beside dark columns,
forming learned, multi-row relatives of the hand-crafted $(1, -1)$ vertical
edge kernel from [subsec_edge_detection](conv-layer.md#subsec_edge_detection). Earlier, we had to supply
an explicit target edge map for gradient descent to learn an edge filter; here,
given nothing but raw garment pixels and class labels, LeNet discovers on its
own that edges and silhouettes are useful building blocks for visual
classification. (The exact assignment of roles across the six channels varies
from run to run.)

### Shuffled Pixels

How much weight should we put on a 1--3 percentage point gain over the MLP?
Taken alone, that margin could be noisy: the MLP's validation accuracy
fluctuates by roughly a point from epoch to epoch
([sec_mlp-implementation](../chapter_multilayer-perceptrons/mlp-implementation.md#sec_mlp-implementation)), and LeNet also differs in depth,
activation function, and learning rate. A cleaner controlled experiment
strips away the single piece of information that only convolutions exploit:
spatial adjacency. Returning to the thought experiment from the chapter
introduction, we draw one fixed random permutation of the 784 pixel positions
and apply that exact same reordering to every training and validation image.

```python
perm = np.random.permutation(28 * 28)  # One fixed order for every image

def shuffle_pixels(images):
    """Rearrange the 784 pixels of every image into the order perm."""
    return images.reshape(len(images), -1)[:, perm].reshape(images.shape)
```

We now apply `shuffle_pixels` with this shared permutation `perm` to every
image in the training and validation splits of `data_shuffled`.

```python
data_shuffled = d2l.FashionMNIST(batch_size=128)
for split in (data_shuffled.train, data_shuffled.val):
    split.data = shuffle_pixels(split.data)  # The stored 8-bit images
```

Visualizing a validation minibatch from `data_shuffled` confirms that permuting
the 784 pixel coordinates destroys all recognizable garment contours, leaving
patterns that look like pure static to human eyes.

```python
data_shuffled.visualize(next(iter(data_shuffled.val_dataloader())))
```

An MLP is completely blind to this permutation, and we do not even need to
retrain it to prove why: permuting the input coordinates merely reorders the
rows of its first weight matrix $\mathbf{W}^{(1)}$. Since every weight is
initialized identically and independently, training on shuffled pixels is
statistically identical to training on the original images, yielding the same
~87% accuracy. For LeNet, however, shuffling destroys spatial locality: every
$5\times5$ kernel now reads 25 pixels scattered randomly across the original
garment. Let us retrain LeNet with the exact same settings on the shuffled
dataset and plot both validation curves side by side.

```python
curves = {'pixels in place': trainer.history['val_acc']}
trainer.board.display = False
trainer.fit(LeNet(lr=2.0), data_shuffled)
curves['pixels shuffled'] = trainer.history['val_acc']
d2l.plot(list(range(1, trainer.max_epochs + 1)), list(curves.values()),
         'epoch', 'validation accuracy', legend=list(curves))
for name, acc in curves.items():  # A single epoch can land a point low
    print(f'{name}: {sum(acc[-5:]) / 5:.3f} averaged over the last 5 epochs')
```

On shuffled pixels, LeNet drops several percentage points to around 85--86% in
a typical run, at or slightly below the MLP. Once spatial neighborhood
structure is destroyed, LeNet's advantage vanishes, confirming that its edge
over the MLP comes directly from its convolutional inductive bias.

Notice that the initial chance-level plateau can reappear here as well, and
just as unpredictably. While it rarely exceeds a few epochs on ordered images,
on shuffled images an unlucky initialization can occasionally leave the model
stuck near chance for much of the 30-epoch run, depressing final accuracy even
further. That instability stems from stacking four sigmoid activations rather
than from the pixel ordering itself; even in runs that escape the plateau
immediately, LeNet on shuffled pixels never surpasses the MLP.

Finally, let us connect LeNet back to the symmetry principles of
[sec_why-conv](why-conv.md#sec_why-conv). Idealized image classifiers would have strictly
translation-equivariant feature layers and a strictly translation-invariant
output, yet LeNet achieves neither exactly: padded convolutions break
equivariance near borders, pooling absorbs only shifts that stay within a
pooling block ([sec_pooling](pooling.md#sec_pooling)), and flattening the final $5\times5$
maps assigns distinct dense weights to every spatial cell. LeNet's shift
tolerance is therefore only partial: sufficient for Fashion-MNIST, where every
garment is neatly centered, though inadequate for unconstrained scenes.

Taken together, our two experiments demonstrate that a CNN can match and
outperform an MLP using less than a third as many parameters, precisely
because weight sharing lets each kernel learn a local visual pattern once and
detect it anywhere on the grid. On tiny $28\times28$ images, that efficiency
is a modest bonus; on the megapixel photographs discussed in
[sec_why-conv](why-conv.md#sec_why-conv), where a single dense layer demands a billion weights,
the same principle determines whether a model can be built at all. Making deep
convolutional networks *easy to train* at scale is the next challenge, and the
sluggish, erratic convergence of LeNet's four sigmoid layers already hints at
why modern architectures had to evolve far beyond 1998.

## Summary

LeNet pairs a convolutional encoder (which progressively trades spatial
resolution for deeper channel representations) with a three-layer fully
connected classifier head. Its convolutional layers hold just 4% of the
parameters yet perform 86% of the multiply-adds, whereas the first dense layer
alone accounts for 78% of the parameters. Trained under the same 30-epoch SGD
setup as the MLP of [sec_mlp-implementation](../chapter_multilayer-perceptrons/mlp-implementation.md#sec_mlp-implementation), LeNet reaches ~88--90%
validation accuracy on Fashion-MNIST (versus ~87% for the MLP) with fewer than
a third of the parameters, automatically learning silhouette and vertical-edge
filters from class labels alone. Shuffling pixel positions erases that gain,
isolating spatial locality as its source. At the same time, propagating
gradients through four sigmoid layers forces a much larger learning rate (2.0
rather than 0.1) and causes unpredictable early training plateaus.

While the overall encoder-plus-head blueprint remains foundational, almost
every individual component of LeNet has since been modernized: ReLUs replaced
sigmoids, max-pooling and strided convolutions replaced average pooling,
global average pooling followed by a single linear layer replaced heavy dense
heads, and normalization layers stabilized deep training. In the next chapter,
beginning with AlexNet ([sec_alexnet](../chapter_convolutional-modern/alexnet.md#sec_alexnet)), we trace these architectural
advances one by one as networks scale up in depth, width, and resolution.

## Exercises

1. [code] **Modern components.** Retrain `LeNet` with the changes below,
   using the training settings of this section, and compare the
   validation accuracy of each variant after 30 epochs with that of
   `LeNet`.
    1. Replace average pooling with max-pooling.
    1. Replace the sigmoid activations with ReLU. If the loss diverges or
       the accuracy stays at chance, lower the learning rate until training
       succeeds, and report the learning rate you used.
    1. Make both changes together, and call the result the modernized
       LeNet. Which of the two changes accounts for most of the difference
       in accuracy?
    1. ● With the weights the model has at the start of training, measure
       for `LeNet` and for the modernized LeNet the norm of the gradient of
       the loss with respect to the first convolutional kernel, and the
       standard deviation of the logits across a minibatch. The derivation
       of Xavier initialization in [subsec_xavier](../chapter_multilayer-perceptrons/numerical-stability-and-init.md#subsec_xavier) assumes inputs
       with zero mean and no nonlinearity. Use the mean of the sigmoid's
       output and its slope
       $\sigma'(0) = 1/4$ to explain your measurements, the learning
       rate that `LeNet` needs, and the epochs at chance at the start of
       its training.
   <a id="ex_lenet-modern-components"></a>

2. [code] **Original MNIST.** Write an `MNIST` data class by adapting
   `d2l.FashionMNIST`, and train both `LeNet` and the MLP of
   [sec_mlp-implementation](../chapter_multilayer-perceptrons/mlp-implementation.md#sec_mlp-implementation) on it, with the settings that each
   uses for Fashion-MNIST. [LeCun et al. (1998)](../references.md#bib-LeCun-Bottou-Bengio-ea-1998) report a
   test error rate below 1% for LeNet-5 on MNIST.
    1. Compare the validation error rate of `LeNet` with this figure. The
       two are measured on the same images: as for Fashion-MNIST, our
       validation set is the dataset's official test set.
    1. For each dataset, compute the difference and the ratio of the
       validation error rates of the two networks. [sec_fashion_mnist](../chapter_linear-classification/image-classification-dataset.md#sec_fashion_mnist) states
       that MNIST makes differences among model classes less visible. Does
       each of the two measures support this statement?

3. [code] **Deeper feature maps.** The text drew the feature maps of the
   first convolutional layer.
    1. Display the 16 feature maps of the second convolutional layer of
       the trained `LeNet`, after its sigmoid, for validation images of
       two classes that are easily confused, for example pullovers and
       coats. Can you still say what a channel responds to? Which channels
       differ most between the two classes?
    1. Train the modernized LeNet of problem
       [Exercise](#ex_lenet-modern-components) and measure the maximum
       activation of each of its two convolutional layers, taken after the
       ReLU, on Fashion-MNIST validation images, on out-of-distribution
       photos such as a cat or a car, and on uniform random noise. Convert
       each photo to a $28 \times 28$ grayscale image, and keep every
       input in $[0, 1]$, the pixel range of `d2l.FashionMNIST`. Do the
       maxima for photos and noise fall inside or clearly outside the
       range observed on the validation images?

4. [code] **Shifted garments.** The text argued that `LeNet` is only
   partly tolerant to shifts.
    1. Shift every validation image by one, two, and four pixels to the
       right, filling the vacated columns with zeros, and measure the
       validation accuracy of the trained `LeNet` on each shifted set.
       Which shifts does the network tolerate? Relate what you find to
       the two pooling layers and to the dense head.
    1. Explain why training `LeNet` on translated copies of its training
       images can improve the accuracy on shifted validation images even
       though its convolutional layers share weights across all
       locations.

    *Adapted from Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html),
    Chapter 6.*

5. [code] **The dense head.** ● [Table](#tab_lenet_cost) shows that the
   first fully connected layer holds 78% of LeNet's parameters.
    1. Replace the entire dense head, from the flatten through the output
       layer, by global average pooling followed by a single linear layer
       from 16 to 10 units. How many parameters does the network now
       have? Before training, predict whether the validation accuracy
       changes by more than one percentage point relative to `LeNet`; then
       retrain and compare.
    1. Instead connect the flattened 400-dimensional convolutional output
       directly to a ten-way linear output layer. How many parameters does
       this network have? Retrain, and compare the accuracy of the two
       reduced heads with each other and with your prediction. What does
       the comparison say about where LeNet's capacity is used?

    *Adapted from Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html),
    Chapter 6.*

[Discussions](https://d2l.discourse.group/t/74)
