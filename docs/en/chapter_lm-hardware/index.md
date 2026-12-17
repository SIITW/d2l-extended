<a id="chap_lm_hardware"></a>

# Hardware for Training and Inference

We have trained a language model on four GPUs and put a price on the tokens
that it will generate ([chap_lm_pretraining](../chapter_lm-pretraining/index.md#chap_lm_pretraining)). Both numbers belonged
to one machine: the reference model trained on the four consumer cards of
our own server, and [sec_lm_budgets](../chapter_lm-pretraining/budgets.md#sec_lm_budgets) timed a generated token on one
of them. Suppose that a colleague offers us a week on a server with eight
data-center GPUs. Would the run finish sooner? Would a token cost less?
Would a model ten times the size run there at all? Nothing that we have
measured answers such questions. We timed a card, and we did not ask why it
gave the numbers that it gave.

The answers come from an idea that we have used once already.
[sec_perf_model](../chapter_computational-performance/performance-model.md#sec_perf_model) described a GPU by its ridge point, the arithmetic
that the chip can do in the time it reads one byte from its memory. An
operation that does less with each byte waits for bytes, and faster
arithmetic does not help it. The argument holds whatever the bytes
cross. They also travel from the host to a card, from one card to the next
and from one server to another, each time over a link with a rate of its
own, and each time we can ask how much arithmetic the work does for every
byte that has to cross. Short messages add one term, a fixed delay before
the first byte arrives. One ratio and one delay are a crude account of such
machines. They turn out to be enough to read a datasheet, to lay out a model
on a cluster and to price a token, and we report the steps at which they
fail.

The chapter works outward from the chip.
[sec_lm_accelerator_design](accelerator-design.md#sec_lm_accelerator_design) reads a datasheet as the record of how a
designer spent die area, power and package edge, and
[sec_lm_kernels](kernels.md#sec_lm_kernels) writes an attention kernel to see what software
must do before a chip delivers what its datasheet states. Then comes the
work. Training, reading a prompt and writing tokens are each limited by a
different number of the same chip ([sec_lm_workload_hardware](workload-hardware.md#sec_lm_workload_hardware)), and
of the bytes that do not fit a GPU, some can live in host memory or on a
drive without stalling it ([sec_lm_memory_tiers](memory-tiers.md#sec_lm_memory_tiers)). Three sections
follow the bytes that leave a chip: over the links inside a server, over the
two networks of a cluster, and through the library that decides how GPUs
exchange a message ([sec_lm_server_paths](server-paths.md#sec_lm_server_paths) to
[sec_lm_collectives](collectives.md#sec_lm_collectives)). All of these sections end in a time, and
[sec_lm_energy_cost](energy-cost.md#sec_lm_energy_cost) converts the times into joules and dollars.

The roofline, number formats, compilation and the ring all-reduce belong to
[chap_performance](../chapter_computational-performance/index.md#chap_performance), which we assume together with the key–value
cache ([sec_kv-cache](../chapter_transformers/kv-cache.md#sec_kv-cache)); we restate what we need in a sentence and do
not teach it again. The algorithms that divide a model among chips, and what
becomes of utilization and of failures on a large cluster, are the subject
of [chap_lm_parallelism](../chapter_lm-parallelism/index.md#chap_lm_parallelism). Kernels for decoding and serving systems
follow in [chap_lm_inference](../chapter_lm-inference/index.md#chap_lm_inference) and [chap_lm_serving](../chapter_lm-serving/index.md#chap_lm_serving), and for
buying and renting we point to the Tools appendix
([sec_hardware_buyers](../chapter_appendix-tools-for-deep-learning/hardware.md#sec_hardware_buyers), [sec_cloud_instances](../chapter_appendix-tools-for-deep-learning/cloud-instances.md#sec_cloud_instances)).

A chapter on hardware has an awkward property: its subject does not fit into
a notebook. We measure the machine that we own, a server with four RTX 4090
cards of 24 GB each, and say of every number which of four kinds it is:
*measured* on that server, *quoted* from a datasheet or a publication,
*computed* from the configuration of a model, or *pending*. The experiments
were also designed for one A100 card, for a server with eight of them joined
by NVLink, and for two such servers on an RDMA network, and those runs have
not been made yet. Where one is missing, the text states a prediction, the
result that would refute it and the machine that will settle it. No number
of a consumer card stands in for a data-center chip.

The tables and plots are recorded runs on our server. Each cell repeats a
few of its points on your GPU and prints the result. One GPU with 24 GB
serves for most pages. The pages on servers, networks and collectives use
two or four cards and show the recorded run alone where they are missing, as
every page does without a GPU. Models enter as configurations with random
weights, so hardly any weights are downloaded. No notebook calls a paid
service.

## Resources and Further Reading
The resources below accompany the sections of this chapter, and each names
the section it goes with. If you read only three, read the chapters on GPUs
and on inference of *How to Scale Your Model*, the fused-attention tutorial
of Triton and *The Datacenter as a Computer*. Between them they cover the
arithmetic of a chip and its links, the writing of a tiled kernel, and what
a building full of such chips costs to run. The chapter has no notebook of
further reading.

**Courses**

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) gives its [second assignment](https://github.com/stanford-cs336/assignment2-systems) to systems: students profile a model and write FlashAttention-2 in Triton. It is the closest companion to [sec_lm_kernels](kernels.md#sec_lm_kernels).
- [CMU 11-868: Large Language Model Systems](https://llmsystem.github.io/llmsystem2026spring/) teaches GPU programming and GPU acceleration before distributed training, which is the order of this chapter and the next.
- The syllabus of [Scalable AI at Berkeley](https://scalable-ai.eecs.berkeley.edu/assets/syllabus.pdf) covers hardware constraints and interconnect topology, and gives each group of students one server with eight GPUs, the kind of machine whose graph [sec_lm_server_paths](server-paths.md#sec_lm_server_paths) draws.

**Chips, kernels and workloads**

- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) derives the performance of a transformer from the numbers of its chips. Read [How to Think About GPUs](https://jax-ml.github.io/scaling-book/gpus/) with [sec_lm_accelerator_design](accelerator-design.md#sec_lm_accelerator_design) and [sec_lm_networks](networks.md#sec_lm_networks), [All About Transformer Inference](https://jax-ml.github.io/scaling-book/inference/) with the decode step of [sec_lm_workload_hardware](workload-hardware.md#sec_lm_workload_hardware), and the chapter on [sharding](https://jax-ml.github.io/scaling-book/sharding/) with the collectives of [sec_lm_server_paths](server-paths.md#sec_lm_server_paths) and [sec_lm_collectives](collectives.md#sec_lm_collectives).
- The [Modal GPU Glossary](https://modal.com/gpu-glossary) defines the vocabulary of [sec_lm_accelerator_design](accelerator-design.md#sec_lm_accelerator_design) and [sec_lm_kernels](kernels.md#sec_lm_kernels), from streaming multiprocessors and warps to tensor cores, with every entry linked to its neighbors.
- The [GPU MODE lectures](https://github.com/gpu-mode/lectures) are talks by practitioners on profiling, microbenchmarks and Triton, a second voice on the methods of [sec_lm_kernels](kernels.md#sec_lm_kernels).
- The [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html) begin about where our RMSNorm kernel begins, and the one on [fused attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) contains the backward pass that [sec_lm_kernels](kernels.md#sec_lm_kernels) leaves to an exercise.
- [Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/), a summer-school tutorial by one of the authors, tells in slides what [sec_lm_workload_hardware](workload-hardware.md#sec_lm_workload_hardware) puts into formulas: why prefill and decode ask for different accelerators.
- The [MLCommons inference benchmarks](https://mlcommons.org/benchmarks/inference-datacenter/) define the scenarios under which published serving rates are measured. Read their rules before you set any such rate beside the frontier of [sec_lm_workload_hardware](workload-hardware.md#sec_lm_workload_hardware).

**Servers, networks and collectives**

- The [Machine Learning Engineering Open Book](https://github.com/stas00/ml-engineering) of Stas Bekman has practical chapters on storage, networks and benchmarking that accompany [sec_lm_memory_tiers](memory-tiers.md#sec_lm_memory_tiers) to [sec_lm_collectives](collectives.md#sec_lm_collectives), and its all-reduce benchmark is an independent check of the one that we use.
- The [NCCL user guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html) documents the environment variables that [sec_lm_collectives](collectives.md#sec_lm_collectives) sets, and [nccl-tests](https://github.com/NVIDIA/nccl-tests) is the benchmark whose two bandwidths [sec_lm_server_paths](server-paths.md#sec_lm_server_paths) defines.

**Storage, power and cost**

- [The Datacenter as a Computer](https://link.springer.com/book/10.1007/978-3-031-01761-2) by Barroso, Hölzle and Ranganathan (third edition) is the standard account of a warehouse full of servers: its storage for [sec_lm_memory_tiers](memory-tiers.md#sec_lm_memory_tiers), its networks for [sec_lm_networks](networks.md#sec_lm_networks), and its power, cooling and total cost of ownership for [sec_lm_energy_cost](energy-cost.md#sec_lm_energy_cost).
- [Latency Numbers Every Programmer Should Know](https://gist.github.com/jboner/2841832) is a famous list and an old one. Read it beside the tiers that [sec_lm_memory_tiers](memory-tiers.md#sec_lm_memory_tiers) measures, as a record of how far the numbers have moved, and never as a source for current ones.
