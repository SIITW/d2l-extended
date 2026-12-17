<a id="chap_cnn"></a>

# Convolutional Neural Networks

Every image classifier we have built so far has ignored the spatial geometry of
images, flattening a two-dimensional pixel grid into a one-dimensional vector.
The MLP in [chap_perceptrons](../chapter_multilayer-perceptrons/index.md#chap_perceptrons) treats a $28 \times 28$ Fashion-MNIST
photo as an unordered list of 784 numbers: if we applied the same fixed random
permutation to the pixels of every image and retrained, the MLP would reach the
exact same accuracy—even though the scrambled images would look like pure static
to human eyes. Humans recognize a sneaker by its outline and textures, which
are patterns formed by *neighboring* pixels, and an outline carries the same
meaning wherever in the frame it appears.

Neuroscience offered an early clue. In classic experiments on cats and monkeys,
Hubel and Wiesel discovered that neurons in the early visual cortex respond to
oriented edges and bars within localized patches of the visual field—each
neuron's *receptive field*
([Hubel and Wiesel 1959](../references.md#bib-Hubel-Wiesel-1959); [Hubel and Wiesel 1962](../references.md#bib-Hubel-Wiesel-1962); [Hubel and Wiesel 1968](../references.md#bib-Hubel-Wiesel-1968)). Later,
[Field (1987)](../references.md#bib-Field-1987) modeled these responses on natural images using a small bank
of local filters swept across every image location ([field_visual](#field_visual)).

<a id="field_visual"></a>

![Six receptive-field filters and their responses to a natural image, adapted from [Field (1987)](../references.md#bib-Field-1987). The left panel shows the filters, the middle panel the input image, and the right panel the filtered responses sampled at intervals proportional to each filter's size. Different filters respond to different local edge patterns.](../../../assets/en/img/field-visual.png)

**Figure.** Six receptive-field filters and their responses to a natural image, adapted from [Field (1987)](../references.md#bib-Field-1987). The left panel shows the filters, the middle panel the input image, and the right panel the filtered responses sampled at intervals proportional to each filter's size. Different filters respond to different local edge patterns.

Inspired by these findings, Fukushima's Neocognitron ([Fukushima 1980](../references.md#bib-Fukushima-1980))
organized local detectors into hierarchical layers repeated across space, and
LeCun and collaborators showed how to train such architectures end to end via
backpropagation to recognize handwritten ZIP codes
([LeCun et al. 1989](../references.md#bib-LeCun-Boser-Denker-ea-1989); [LeCun et al. 1995](../references.md#bib-LeCun-Jackel-Bottou-ea-1995)). Deeper layers of
trained vision networks even exhibit representational parallels with higher
stages of the primate visual pathway ([Kuzovkin et al. 2018](../references.md#bib-Kuzovkin-Vicente-Petton-ea-2018)), though
biology served as architectural inspiration rather than a blueprint for silicon
computation.

At the heart of these architectures lies the *convolutional layer*, which slides
a small shared kernel of weights across every neighborhood of an image. Each
output unit depends only on nearby pixels, and shifting the input simply shifts
the output, building locality and translation equivariance directly into the
network while slashing parameter counts by orders of magnitude. These
*convolutional neural networks* (CNNs) drove the watershed breakthrough on
ImageNet ([Deng et al. 2009](../references.md#bib-Deng-Dong-Socher-ea-2009); [Krizhevsky et al. 2012](../references.md#bib-Krizhevsky-Sutskever-Hinton-2012)) and
remain a cornerstone of computer vision alongside vision transformers
([chap_transformers](../chapter_transformers/index.md#chap_transformers)).

This chapter derives and builds CNNs from first principles in three steps. We
begin by showing that enforcing locality and translation equivariance on a dense
layer leaves convolution as the unique linear choice ([sec_why-conv](why-conv.md#sec_why-conv)),
then implement two-dimensional cross-correlation, learn an edge-detecting kernel
by gradient descent, recast convolution as matrix multiplication (*im2col*), and
trace how stacked layers widen receptive fields ([sec_conv_layer](conv-layer.md#sec_conv_layer)). Next,
we control spatial resolution, field of view, and feature capacity through
padding, stride, and dilation ([sec_padding](padding-and-strides.md#sec_padding)), multi-channel filter
banks and $1 \times 1$ bottlenecks ([sec_channels](channels.md#sec_channels)), and local and
global pooling ([sec_pooling](pooling.md#sec_pooling)). Finally, we assemble these pieces into
LeNet ([sec_lenet](lenet.md#sec_lenet)), compare it against our MLP on Fashion-MNIST,
inspect its learned first-layer filters, and retrain LeNet on pixel-shuffled
images, which by symmetry leave the MLP's accuracy unchanged, to isolate the
contribution of spatial inductive bias. Modern deep
convolutional architectures follow in [chap_modern_cnn](../chapter_convolutional-modern/index.md#chap_modern_cnn).

## Resources and Further Reading
The resources below accompany the sections of this chapter; each names the
section it goes with. All are freely accessible online except where noted.

**Books**

- [Deep Learning (Goodfellow, Bengio & Courville)](https://www.deeplearningbook.org/): free HTML; Chapter 9 develops sparse interactions, parameter sharing, and equivariance in detail ([sec_why-conv](why-conv.md#sec_why-conv), [sec_pooling](pooling.md#sec_pooling)).
- [Understanding Deep Learning (Simon J. D. Prince)](https://udlbook.github.io/udlbook/): free PDF; Chapter 10 covers convolutions, stride, dilation, and receptive fields with clear geometric figures ([sec_conv_layer](conv-layer.md#sec_conv_layer), [sec_padding](padding-and-strides.md#sec_padding)).
- [Neural Networks and Deep Learning (Michael Nielsen)](http://neuralnetworksanddeeplearning.com/chap6.html): free online; Chapter 6 introduces convolutional layers, shared weights, and pooling from first principles ([sec_conv_layer](conv-layer.md#sec_conv_layer), [sec_pooling](pooling.md#sec_pooling)).

**Courses and video lectures**

- [Stanford CS231n: Deep Learning for Computer Vision](https://cs231n.github.io/convolutional-networks/): free notes; the "Convolutional Networks" module (layer arithmetic, parameter counting, layer patterns) is a widely used online companion to this chapter ([sec_padding](padding-and-strides.md#sec_padding), [sec_channels](channels.md#sec_channels)).
- [Michigan EECS 498-007: Deep Learning for Computer Vision (Justin Johnson)](https://web.eecs.umich.edu/~justincj/teaching/eecs498/): free lecture videos working through convolution and pooling arithmetic at this chapter's pace ([sec_conv_layer](conv-layer.md#sec_conv_layer), [sec_pooling](pooling.md#sec_pooling)).

**Tutorials, notes, and interactive**

- [A guide to convolution arithmetic for deep learning (Dumoulin & Visin, 2016)](https://arxiv.org/abs/1603.07285): free, with companion [animations](https://github.com/vdumoulin/conv_arithmetic); visual reference for padding, stride, dilation, and transposed convolutions ([sec_padding](padding-and-strides.md#sec_padding)).
- [CNN Explainer (Wang et al., Polo Club)](https://poloclub.github.io/cnn-explainer/): interactive browser convnet for inspecting activations, kernels, and receptive fields ([sec_channels](channels.md#sec_channels), [sec_lenet](lenet.md#sec_lenet)).
- [Computing Receptive Fields of Convolutional Neural Networks (Araujo, Norris & Sim, 2019, *Distill*)](https://distill.pub/2019/computing-receptive-fields/): derives the closed-form receptive-field arithmetic introduced in [sec_conv_layer](conv-layer.md#sec_conv_layer), including strided and multi-path cases.
- [Conv Nets: A Modular Perspective (Chris Olah)](https://colah.github.io/posts/2014-07-Conv-Nets-Modular/): short classic building intuition for convolution as structured weight sharing ([sec_why-conv](why-conv.md#sec_why-conv)).
- [Image Kernels Explained Visually (Victor Powell)](https://setosa.io/ev/image-kernels/): interactive tool for sliding hand-designed kernels over an image, complementing [sec_conv_layer](conv-layer.md#sec_conv_layer).
- [Feature Visualization (Olah, Mordvintsev & Schubert, 2017, *Distill*)](https://distill.pub/2017/feature-visualization/): visual exploration of what convnet units respond to, accompanying [sec_lenet](lenet.md#sec_lenet).

**Foundational papers**

- [Gradient-Based Learning Applied to Document Recognition (LeCun, Bottou, Bengio & Haffner, 1998, *Proc. IEEE*)](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf): free PDF; the LeNet-5 paper behind [sec_lenet](lenet.md#sec_lenet).
- [Backpropagation Applied to Handwritten Zip Code Recognition (LeCun et al., 1989, *Neural Computation*)](https://doi.org/10.1162/neco.1989.1.4.541): the first convnet trained end to end with backpropagation (paywalled) ([sec_lenet](lenet.md#sec_lenet)).
- [Neocognitron (Fukushima, 1980, *Biological Cybernetics*)](https://doi.org/10.1007/BF00344251): the pre-backpropagation ancestor of alternating convolution and pooling stages (paywalled) ([sec_pooling](pooling.md#sec_pooling)).
- [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex (Hubel & Wiesel, 1962, *J. Physiology*)](https://pmc.ncbi.nlm.nih.gov/articles/PMC1359523/): free (PMC); the biological root of local receptive fields and hierarchical feature detection ([sec_why-conv](why-conv.md#sec_why-conv)).
