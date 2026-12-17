<a id="chap_computation"></a>

# Computation

Up to now we have relied on frameworks to manage model construction, parameters,
initialization, and device execution behind the scenes. Moving from textbook
prototypes to production-scale systems requires opening that black box. Training
an 8-billion-parameter language model in 32-bit floating point with Adam
demands 128 GB of parameter, gradient, and optimizer state before storing a
single activation, and runs across thousands of GPUs where hardware failures
interrupt training every few hours. At that scale, understanding how frameworks
represent, initialize, compute with, and persist models is essential.

Everything in this chapter builds on one central data structure: a neural
network is a *tree of modules* whose leaves hold its *state* (trainable
parameters and fixed buffers alike), each addressed by its path from the root.
The first half of the chapter develops that structural abstraction and shows how
framework operations traverse it. We begin with module hierarchies, container
registration, residual skip connections, lazy shape inference, and config-driven
builders ([sec_model_construction](model-construction.md#sec_model_construction)), then open the state tree to separate
trainable parameters from non-trainable buffers, derive the 16-byte-per-parameter
memory floor of fp32 Adam training, count parameters without allocating storage,
and share or freeze weights ([sec_parameters](parameters-state-memory.md#sec_parameters)). Next, we move from
per-layer variance rules to whole-tree and residual initialization, showing why
unscaled residual branches amplify activation variance as $(1 + g^2)^N$ and how
$1/\sqrt{N}$ or zero output-projection scaling stabilizes deep stacks
([sec_init_param](init.md#sec_init_param)), before extending the framework with stateless layers,
parameterized layers (`RMSNorm`), fixed-buffer layers (`RandomFeatures`), and
custom backward rules via the straight-through estimator
([sec_custom_layer](custom-layers.md#sec_custom_layer)).

The second half turns from model structure to numerical representation,
persistence, hardware execution, and diagnostics. We compare fp32, fp16, and
bf16, explaining why 16-bit weights round away small updates and how
mixed-precision training pairs fp32 master weights with 16-bit compute and fp16
loss scaling ([sec_numerics](numerics.md#sec_numerics)). We then contrast unsafe `pickle` archives
with code-free `safetensors` files, construct atomic five-part training
checkpoints that resume bit for bit, and audit missing or unexpected keys when
loading pretrained backbones ([sec_read_write](saving-loading.md#sec_read_write)). Finally, we place
tensors and models on GPUs, time asynchronous command queues accurately, dissect
GPU memory alongside $O(\sqrt{K})$ activation checkpointing
([sec_use_gpu](gpus-devices-memory.md#sec_use_gpu)), and combine pseudorandom seed control and GPU
determinism with non-invasive forward and backward hooks ([sec_repro](reproducibility-inspection.md#sec_repro)).

## Resources and Further Reading
The resources below accompany the sections of this chapter; each names the
section it goes with. All are freely accessible online except where noted.

**Books**

- [Deep Learning with PyTorch (Stevens, Antiga & Viehmann)](https://web.archive.org/web/20211012030609/https://pytorch.org/assets/deep-learning/Deep-Learning-with-PyTorch.pdf): free PDF from the PyTorch team (archived copy); Part 1 covers tensors, storage, autograd, and `nn.Module` at the same level as [sec_model_construction](model-construction.md#sec_model_construction) and [sec_parameters](parameters-state-memory.md#sec_parameters).
- [Machine Learning Systems (Vijay Janapa Reddi)](https://mlsysbook.ai/): free online; the systems view around this chapter, covering frameworks, data pipelines, training infrastructure, and efficient deployment ([sec_use_gpu](gpus-devices-memory.md#sec_use_gpu), [sec_repro](reproducibility-inspection.md#sec_repro)).

**Courses and video lectures**

- [CMU 10-414/714: Deep Learning Systems (Chen & Kolter)](https://dlsyscourse.org/): free lectures and assignments in which students build "needle", a miniature framework with autograd, modules, initialization, and GPU support ([sec_model_construction](model-construction.md#sec_model_construction), [sec_init_param](init.md#sec_init_param), [sec_use_gpu](gpus-devices-memory.md#sec_use_gpu)).
- [Neural Networks: Zero to Hero (Andrej Karpathy)](https://karpathy.ai/zero-to-hero.html): free video series building autograd, modules, and training loops from scratch in plain Python ([sec_model_construction](model-construction.md#sec_model_construction), [sec_custom_layer](custom-layers.md#sec_custom_layer)).
- [fast.ai Part 2: Deep Learning Foundations (Howard et al.)](https://course.fast.ai/Lessons/part2.html): free course rebuilding a training framework from tensor operations upward, including modules, initialization, and mixed precision ([sec_model_construction](model-construction.md#sec_model_construction), [sec_init_param](init.md#sec_init_param), [sec_numerics](numerics.md#sec_numerics)).

**Tutorials, notes, and interactive**

- [PyTorch internals (Edward Yang)](http://blog.ezyang.com/2019/05/pytorch-internals/): a guided tour of tensors, strides, dispatch, and autograd inside PyTorch, one level below [sec_model_construction](model-construction.md#sec_model_construction).
- [JAX: The Sharp Bits](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html): pure functions, explicit PRNG keys, and JIT constraints, distilling the functional design behind JAX as a list of practical gotchas ([sec_parameters](parameters-state-memory.md#sec_parameters), [sec_repro](reproducibility-inspection.md#sec_repro)).
- [Train With Mixed Precision (NVIDIA)](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html): the vendor guide to fp16/bf16 arithmetic and loss scaling that [sec_numerics](numerics.md#sec_numerics) distills.
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic (David Goldberg)](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html): the standard reference beneath every rounding and overflow issue in [sec_numerics](numerics.md#sec_numerics).
- [Making Deep Learning Go Brrrr From First Principles (Horace He)](https://horace.io/brrr_intro.html): a first-principles account of compute, memory bandwidth, and framework overhead ([sec_use_gpu](gpus-devices-memory.md#sec_use_gpu)).
- [safetensors (Hugging Face)](https://huggingface.co/docs/safetensors/index): the file format for sharing weights without executing code on load, and why it replaced pickle-based checkpoints ([sec_read_write](saving-loading.md#sec_read_write)).
- [Reproducibility (PyTorch notes)](https://pytorch.org/docs/stable/notes/randomness.html): determinism flags, their performance costs, and their limits, complementing [sec_repro](reproducibility-inspection.md#sec_repro).

**Foundational papers**

- [Automatic Differentiation in Machine Learning: a Survey (Baydin, Pearlmutter, Radul & Siskind, 2018, *JMLR*)](https://jmlr.org/papers/v18/17-468.html): the definitive survey of forward- and reverse-mode autodiff, the algorithm behind every custom gradient in [sec_custom_layer](custom-layers.md#sec_custom_layer).
- [Mixed Precision Training (Micikevicius et al., 2018)](https://arxiv.org/abs/1710.03740): the origin of the fp16 + master-weights + loss-scaling recipe in [sec_numerics](numerics.md#sec_numerics).
- [PyTorch: An Imperative Style, High-Performance Deep Learning Library (Paszke et al., 2019)](https://arxiv.org/abs/1912.01703): the design rationale (eager execution, autograd, caching allocator) for the imperative style of [sec_model_construction](model-construction.md#sec_model_construction) and [sec_use_gpu](gpus-devices-memory.md#sec_use_gpu).
