<a id="sec_multi_gpu_concise"></a>

# Data Parallelism in Practice

In [sec_multi_gpu](multiple-gpus.md#sec_multi_gpu), our hand-written data-parallel loop slowed LeNet
down on two GPUs for two reasons: a single Python thread dispatched kernels to
both GPUs sequentially, and the allreduce waited until the entire backward pass
had finished even though the last layers' gradients were ready much earlier.

Production data-parallel tools eliminate both bottlenecks: they either run one
host process per GPU or
compile a single sharded program across all GPUs, and they group gradients into *buckets* whose allreduces start as
soon as each bucket fills during the backward pass. To test how much of the
gradient exchange can be hidden behind backward compute, we move from LeNet to
ResNet-18 on $64 \times 64$ Fashion-MNIST images (2.2G multiply-adds per
image, ~300 training FLOPs per byte of its 45 MB gradient, keeping one RTX 4090 busy for
~100 ms per 256-image step). We verify what the parallel step computes via a
one-step check and measure weak and strong scaling across one, two, and four
GPUs against our cost model.

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```python
import json
import os
import random
import sys
```

<a id="subsec_mgp-production"></a>

## Production Data Parallelism

### The Execution Model

Every modern framework drives $k$ GPUs using one of two *single program,
multiple data* (SPMD) designs:

1. **Multi-process ($k$ copies + collective library):** A launcher starts $k$
   independent Python processes—one per GPU, each with its own *rank* in
   $\{0, \ldots, k-1\}$ and its own CPU thread—that synchronize gradients
   through NCCL. Any Python code can run inside each process.
2. **Compiler-partitioned single program:** The user writes a single-device
   step and annotates the sharding of its inputs on a device mesh; the
   compiler partitions the computation and inserts and schedules the collective
   operations automatically ([Xu et al. 2021](../references.md#bib-Xu-Lee-Chen-ea-2021)).

PyTorch uses the multi-process design: `torchrun` launches $k$ processes and
`DistributedDataParallel` (DDP) wraps the model. Because a notebook is a
single process, our helper `torchrun` writes a self-contained script to a
temporary file, runs `torchrun --standalone --nproc-per-node=k`, and parses
the JSON output of each rank.

```python
#@save
import glob
import subprocess
import tempfile

def torchrun(script, nproc, *args, env=None):  #@save
    """Run Python source in nproc processes; return their JSON lines."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'script.py')
        with open(path, 'w') as f:
            f.write(script)
        launcher = os.path.join(os.path.dirname(sys.executable), 'torchrun')
        # Each process prints to a file of its own (--redirects 1), so that
        # the lines of different processes cannot interleave
        run = subprocess.run(
            [launcher, '--standalone', f'--nproc-per-node={nproc}',
             '--log-dir', tmp, '--redirects', '1', path, *map(str, args)],
            capture_output=True, text=True, env={**os.environ, **(env or {})})
        if run.returncode != 0:
            raise RuntimeError(run.stderr[-3000:])
        logs = sorted(glob.glob(f'{tmp}/*/attempt_0/*/stdout.log'),
                      key=lambda log: int(log.split(os.sep)[-2]))  # By rank
        return [json.loads(line) for log in logs for line in open(log)
                if line.startswith('{')]

def init_distributed():  #@save
    """Join the process group of torchrun; return the rank, the number of
    processes, and the GPU of this process."""
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    torch.distributed.init_process_group('nccl', device_id=device)
    return (torch.distributed.get_rank(), torch.distributed.get_world_size(),
            device)
```

### Overlapping Communication with the Backward Pass

Production frameworks pack gradients into *buckets* of a few tens of megabytes
in reverse layer order (the order in which backpropagation produces them) and
launch each bucket's asynchronous allreduce as soon as its last gradient is
ready ([Li et al. 2020](../references.md#bib-Li-Zhao-Varma-ea-2020)) ([Figure](#fig_ddp_overlap)).

<a id="fig_ddp_overlap"></a>

![Top: the allreduce waits for the whole backward pass. Bottom: the gradients are grouped into buckets, and each bucket's allreduce starts as soon as the backward pass has produced it. Only the last bucket runs after the backward pass has ended, and the earlier ones are hidden only if each allreduce finishes while the backward pass is still running.](../../../assets/en/img/mdl-perf-ddp-overlap.svg)

**Figure.** Top: the allreduce waits for the whole backward pass. Bottom: the gradients are grouped into buckets, and each bucket's allreduce starts as soon as the backward pass has produced it. Only the last bucket runs after the backward pass has ended, and the earlier ones are hidden only if each allreduce finishes while the backward pass is still running.

Bucket size trades off per-call latency $\alpha$ against overlap: tiny buckets
pay $\alpha$ many times, while a single giant bucket cannot start until the
backward pass finishes. Under the ideal *bucket model* of overlap—assuming
inter-GPU links are fast enough to finish each bucket before the next fills
and that communication does not slow down concurrent backward kernels—every
bucket except the last is hidden behind the backward pass.

DDP closes the first bucket at 1 MiB and subsequent buckets at 25 MiB
(`bucket_cap_mb`). For ResNet-18's 45 MB of gradients, DDP forms three buckets
of ~9, 26, and 9 MB (the final 9 MB bucket holds the early layers, computed
last).

### The Training Step

We define the small-image ResNet-18 of [sec_resnet](../chapter_convolutional-modern/resnet.md#sec_resnet) (`#@save`d for
[chap_cv](../chapter_computer-vision/index.md#chap_cv)) and count its gradient bytes $S$ (45 MB in fp32):

```python
def resnet18(num_classes, in_channels=1):  #@save
    """ResNet-18 for small images: a 3x3 stem without max-pooling, He
    initialization."""
    def stage(num_channels, first=False):
        return [d2l.Residual(num_channels, use_1x1conv=not first,
                             strides=1 if first else 2),
                d2l.Residual(num_channels)]
    net = nn.Sequential(
        # No stem bias: the batch normalization after the conv removes it
        nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(64), nn.ReLU(),
        *stage(64, first=True), *stage(128), *stage(256), *stage(512),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, num_classes))
    with torch.no_grad():  # Create the lazy parameters of the blocks
        net.eval()(torch.zeros(1, in_channels, 32, 32))
    for m in net.modules():  # He initialization, zero biases
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return net.train()
```

Next, we load Fashion-MNIST and compute ResNet-18's parameter count
`num_params` and fp32 gradient volume `S`:

We also compute the reverse-order 1 MiB and 25 MiB gradient `buckets` that DDP
packs before launching allreduces.

```python
d2l.FashionMNIST()                   # Download once, before any process runs
net = resnet18(10)
num_params = d2l.num_params(net)
S = 4 * num_params                   # Gradient bytes in fp32
# DDP's buckets: the gradients in the order in which the backward pass
# produces them, the reverse of the parameters', the first bucket closed
# at 1 MiB and every later one at 25 MiB
buckets, size = [], 0
for p in reversed(list(net.parameters())):
    size += 4 * p.numel()
    if size >= (25 if buckets else 1) * 2**20:
        buckets, size = buckets + [size], 0
buckets += [size] if size else []
last_bucket = buckets[-1]            # Bytes of the bucket sent last
print(f'{num_params / 1e6:.1f}M parameters, S = {S / 1e6:.0f} MB in buckets '
      f'of {", ".join(f"{b / 1e6:.1f}" for b in buckets)} MB')
```

We now define the data-parallel training step on $64 \times 64$ Fashion-MNIST
images:

`TRAIN_DDP` wraps `resnet18` in `DDP` and times `train_step` across processes
(with optional `model.no_sync()` and kernel profiling).

```python
TRAIN_DDP = r'''
import contextlib, json, sys, torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from d2l import torch as d2l

rank, k, device = d2l.init_distributed()
torch.backends.cudnn.benchmark = True  # Tune convolutions for fixed shapes
# b examples per GPU and step; sync=0 skips the gradient allreduce, and
# profile=1 also reports the device time per step of NCCL and other kernels
b, num_steps, seed, sync, profile = map(int, sys.argv[1:])
torch.manual_seed(seed)                # The same permutations everywhere

data = d2l.FashionMNIST().train        # A copy on every GPU, at 64 x 64
X = F.interpolate(data.data.to(device)[:, None] / 255, 64, mode='bilinear')
y = data.targets.to(device)
model = DDP(d2l.resnet18(10).to(device), device_ids=[device])
opt = torch.optim.SGD(model.parameters(), lr=0.1)

def minibatches():
    """This process's b examples of every global minibatch of k * b."""
    while True:
        perm = torch.randperm(len(y), device=device)
        for s in range(len(y) // (k * b)):
            yield perm[(s * k + rank) * b:][:b]

def train_step(i):
    opt.zero_grad(set_to_none=True)
    # Under no_sync, which must enclose the forward pass as well, each GPU
    # keeps its own gradient
    with model.no_sync() if not sync else contextlib.nullcontext():
        F.cross_entropy(model(X[i]), y[i]).backward()
    opt.step()

batches = minibatches()
t = d2l.Benchmark(lambda: train_step(next(batches)), warmup=10,
                  repeats=num_steps).time
result = {'rank': rank, 'step_time': t}
if profile:
    kernels = d2l.kernel_times(lambda: train_step(next(batches)))
    result['comm'] = sum(ms for name, ms in kernels.items() if 'nccl' in name)
    result['compute'] = sum(kernels.values()) - result['comm']
print(json.dumps(result))
dist.destroy_process_group()
'''
```

### A One-Step Check

Unlike LeNet, ResNet-18 contains batch normalization ([sec_batch_norm](../chapter_convolutional-modern/batch-norm.md#sec_batch_norm)),
which normalizes each channel by its minibatch mean and variance. When a
minibatch of 256 examples is split across two GPUs, does each GPU normalize by
its own 128-example shard statistics (matching gradient accumulation over two
128-example micro-batches on one GPU), or do the GPUs synchronize global
256-example statistics across cards? Let us test the two-GPU update against
both single-GPU references.

```python
CHECK_DDP = r'''
import copy, json, sys, torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from d2l import torch as d2l

rank, k, device = d2l.init_distributed()
torch.backends.cudnn.allow_tf32 = False  # Full fp32 convolutions
torch.manual_seed(int(sys.argv[1]))      # The same model and data everywhere
X = torch.rand(256, 1, 64, 64, device=device)
y = torch.randint(0, 10, (256,), device=device)
model = d2l.resnet18(10).to(device)
ref = copy.deepcopy(model)               # An unwrapped copy for one GPU

def update(net, shards):
    """Parameter change of one SGD step on the mean loss over the shards."""
    before = [p.detach().clone() for p in net.parameters()]
    for X_j, y_j in shards:
        (F.cross_entropy(net(X_j), y_j) / len(shards)).backward()
    with torch.no_grad():
        for p, b in zip(net.parameters(), before):
            p -= 0.1 * p.grad
    return [p.detach() - b for p, b in zip(net.parameters(), before)]

ddp = update(DDP(model, device_ids=[device]),
             [(X.chunk(k)[rank], y.chunk(k)[rank])])
if rank == 0:
    gap = lambda u: max((a - b).abs().max().item() for a, b in zip(ddp, u))
    halves = update(copy.deepcopy(ref), list(zip(X.chunk(k), y.chunk(k))))
    print(json.dumps({'largest': max(u.abs().max().item() for u in ddp),
                      'full': gap(update(ref, [(X, y)])),
                      'halves': gap(halves)}))
dist.destroy_process_group()
'''
if d2l.num_gpus() >= 2:
    r = d2l.torchrun(CHECK_DDP, 2, random.getrandbits(32))[0]
    print(f"largest update {r['largest']:.1e}\n"
          f"largest difference from one GPU on all 256: {r['full']:.1e}\n"
          f"largest difference from one GPU on two accumulated halves: "
          f"{r['halves']:.1e}")
```

By default, PyTorch DDP normalizes each GPU's shard with local per-shard
statistics—matching the two accumulated halves to ~$10^{-7}$ while differing
from full-batch statistics by several percent (converting to
`nn.SyncBatchNorm` synchronizes global statistics at the cost of extra
collectives; Exercise [Exercise](#ex_mgp-syncbn)).

<a id="subsec_mgp-scaling"></a>

## Scaling on Four GPUs

We now measure weak scaling (256 examples per GPU) and strong scaling (512
examples globally) across $k \in \{1, 2, 4\}$ GPUs.

```python
def step_time(k, b, num_steps=50):
    """Seconds per DDP step on k GPUs with b examples per GPU."""
    ranks = d2l.torchrun(TRAIN_DDP, k, b, num_steps, random.getrandbits(32),
                         1, 0)          # Allreduce the gradients, no profile
    return max(r['step_time'] for r in ranks)
```

First we measure $\beta_\textrm{link}$ on a bare 256 MB allreduce through NCCL
and compare two predictions for the exposed communication time
$t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$ under weak scaling:

1. **No overlap:** the entire ring allreduce of $S = 45$ MB is exposed
   ($\frac{2(k-1)}{k} S \beta_\textrm{link}$).
2. **Full bucket overlap:** only the final bucket/buffer ($last\_bucket$) is
   exposed after the backward pass ends.

```python
ALLREDUCE = r'''
import json, torch
import torch.distributed as dist
from d2l import torch as d2l

_, _, device = d2l.init_distributed()
x = torch.zeros(2**26, device=device)   # 64M floats: 256 MB
t = d2l.Benchmark(lambda: dist.all_reduce(x), repeats=10).time
print(json.dumps({'beta_link': t / x.nbytes}))  # Each GPU sends S at k = 2
dist.destroy_process_group()
'''
def allreduce_beta(env=None):
    """beta_link of a bare 256 MB allreduce on two GPUs: the seconds
    per byte that each GPU sends."""
    return max(r['beta_link'] for r in d2l.torchrun(ALLREDUCE, 2, env=env))
```

Calling `allreduce_beta()` yields the measured link cost `beta_link`, from
which we compute `exposed[k]` for $k \in \{2, 4\}$ GPUs under both the
un-overlapped ($2(k-1)S\beta_\textrm{link}/k$) and full-overlap (`last_bucket`)
models:

```python
if d2l.num_gpus() >= 2:
    beta_link = allreduce_beta()
    print(f'bus bandwidth = {1e-9 / beta_link:.2f} GB/s '
          f'(beta_link = {1e9 * beta_link:.2f} ns/byte)')
    exposed = {}                   # Predicted exposed seconds per step
    for k in (2, 4):
        ring = 2 * (k - 1) / k     # Bytes that each GPU sends, per byte of S
        exposed[k] = (ring * S * beta_link, ring * last_bucket * beta_link)
        print(f'k={k}: exposed {1e3 * exposed[k][0]:.0f} ms without overlap '
              f'({ring:.1f} S beta_link), {1e3 * exposed[k][1]:.0f} ms with '
              f'full overlap (last bucket)')
```

We now benchmark weak scaling at 256 examples per GPU (`step_time(k, 256)`)
across $k \in \{1, 2, 4\}$ GPUs and compare the measured throughput, scaling
efficiency, and exposed overhead `weak[k] - weak[1]` against both predictions:

```python
ks = [k for k in (1, 2, 4) if k <= d2l.num_gpus()]
weak = {k: step_time(k, 256) for k in ks}
for k in ks:
    print(f'{k} GPU(s): {k * 256 / weak[k]:5.0f} examples/s, speedup '
          f'{k * weak[1] / weak[k]:.2f}, efficiency {weak[1] / weak[k]:.0%}')
    if k > 1:  # Predicted: the one-GPU step plus the exposed communication
        none, full = (weak[1] / (weak[1] + e) for e in exposed[k])
        print(f'{"":10s}predicted {none:.0%} without overlap, {full:.0%} '
              f'with full overlap; exposed {1e3 * (weak[k] - weak[1]):.0f} ms')
```

At ~2.4 GB/s bus bandwidth, an un-overlapped allreduce of 45 MB takes ~18 ms
on two GPUs and ~28 ms on four. In our weak-scaling measurements, four GPUs
achieve $3.1\text{--}3.3\times$ the throughput of one GPU (77–83% scaling
efficiency)—matching the *no-overlap* prediction closely and falling well
short of the full-overlap bucket prediction.

Under strong scaling (fixed global batch of 512 examples, so each of the $k$
GPUs processes $512/k$ examples while communication volume stays fixed),
efficiency drops further at $k = 4$:

```python
strong = {k: step_time(k, 512 // k) for k in ks}
for k in ks:
    print(f'{k} GPU(s), {512 // k} examples each: speedup '
          f'{strong[1] / strong[k]:.2f}, efficiency '
          f'{strong[1] / strong[k] / k:.0%}')
d2l.plot(ks, [ks, [k * weak[1] / weak[k] for k in ks],
              [strong[1] / strong[k] for k in ks]], 'GPUs', 'speedup',
         legend=['linear', 'weak (256 per GPU)', 'strong (512 in all)'],
         fmts=('k:', '-o', '--s'))
```

### Assumptions of the Bucket Model

Why did overlap hide so little of the communication? The bucket model assumes
that (1) each bucket's allreduce starts during the backward pass, (2) NCCL
runs at its bare benchmark rate, and (3) backward compute kernels do not slow
down when NCCL runs alongside them. Profiling GPU 0 across three configurations—1
GPU, 2 GPUs without communication, and 2 GPUs with communication—tests all
three assumptions:

```python
def profile_step(k, b, communicate=True):
    """Seconds per DDP step on k GPUs with b examples per GPU, and device
    milliseconds per step on GPU 0 of computation and of NCCL's kernels;
    without communication, every GPU steps on its own shard's gradient."""
    ranks = d2l.torchrun(TRAIN_DDP, k, b, 50, random.getrandbits(32),
                         int(communicate), 1)
    return (max(r['step_time'] for r in ranks), ranks[0]['compute'],
            ranks[0]['comm'])
```

Running `profile_step` at $b = 256$ examples per GPU across the three
configurations—one GPU, two GPUs without gradient synchronization, and two GPUs
with allreduce—separates wall-clock step time into device compute and NCCL
kernel time:

```python
if d2l.num_gpus() >= 2:
    for k, communicate in ((1, True), (2, False), (2, True)):
        t, compute, comm = profile_step(k, 256, communicate)
        name = f'{k} GPU' + ('s' if k > 1 else '') + (
            '' if communicate else ' without communication')
        print(f'{name + ":":30s}{1e3 * t:6.1f} ms per step; GPU 0 computes '
              f'{compute:6.1f} ms, communicates {comm:5.1f} ms')
```

Two GPUs without communication step at the exact same speed as one GPU, and
NCCL's kernels run for 20–22 ms (matching the 18 ms bare benchmark). What
fails is the third assumption: **when NCCL runs concurrently with the backward
pass, the compute kernels themselves slow down by 8–13 ms**. On GPUs without
peer-to-peer access, NCCL copies data through host memory using its own GPU
SM kernels, which occupy streaming multiprocessors and memory bandwidth that
the backward pass would otherwise use.

An undocumented NCCL flag (`NCCL_SHM_USE_CUDA_MEMCPY=1`, present in
NCCL 2.28–2.30) can offload those host-memory copies to the GPU's DMA copy
engines in bare microbenchmarks:

The same flag deadlocks DDP when its allreduces overlap with backward compute.

```python
if d2l.num_gpus() >= 2:
    # An undocumented parameter of NCCL's transport through host memory. It
    # exists in NCCL 2.28.9 (bundled with PyTorch 2.11) and 2.30.4 (with
    # jaxlib 0.12); the library of NCCL 2.31.2 no longer contains it
    beta_ce = allreduce_beta({'NCCL_SHM_USE_CUDA_MEMCPY': '1'})
    print(f'bus bandwidth {1e-9 / beta_link:.2f} GB/s by default, '
          f'{1e-9 / beta_ce:.2f} GB/s with the copy engines '
          f'({beta_link / beta_ce:.1f}x)')
```

On data-center GPUs connected by NVLink (450–900 GB/s per direction,
[subsec_hw-interconnects](hardware.md#subsec_hw-interconnects)), ResNet-18's 45 MB allreduce takes well
under a millisecond and achieves near-linear scaling. Even with ideal scaling,
however, data parallelism still replicates all $16N$ bytes of parameter and
optimizer state on every card; [sec_sharding](sharding.md#sec_sharding) partitions that state
across GPUs.

## Summary

Production data parallelism drives $k$ GPUs either via $k$ independent
processes synchronized through NCCL or via a single
compiler-partitioned program, grouping gradients
into buckets of 25–30 MiB to overlap allreduces with the backward pass. A
one-step check against single-GPU references reveals whether batch
normalization uses per-shard statistics or global
statistics via extra collectives. On our four RTX 4090s (communicating through host memory at
2.4 GB/s bus bandwidth), four GPUs deliver $3.1\text{--}3.3\times$ single-GPU
throughput under weak scaling, and kernel profiling shows that SM contention
from host-staged NCCL kernels claws back most of the time saved by overlapping
communication with backward computation.

## Exercises

1. [code] **Splitting the data.** In `TRAIN_DDP`, rank $r$ takes the slice
   starting at $(sk + r)b$ in step $s$ from a shared random permutation.
    1. Remove `rank` from this offset so every process takes the same $b$
       examples. Predict how `step_time` at $k = 2$ and the averaged gradient
       behave, and verify by printing a minibatch checksum on each rank.
    1. Restore the offset but give each rank a different random seed. Which
       property of the minibatch split is lost?
    1. Propose a lightweight runtime assertion that catches identical data
       shards across ranks on the first step.

2. **Weak-scaling extrapolation.** Suppose a step on $k$ GPUs takes single-GPU time $t_1$ plus exposed communication proportional to the ring traffic $2(k-1)S/k$.
    1. Express the weak-scaling efficiency $E(k) = t_1 / t_{\textrm{step}}(k)$ in terms of a single constant, calibrate it on the measured $E(2)$, and compare its prediction for $E(4)$ with the measured value in [subsec_mgp-scaling](#subsec_mgp-scaling).
    1. With gradient accumulation over $a$ micro-batches of 256 examples per GPU (communicating only on the last micro-batch), find the smallest $a$ that raises $E(4)$ to 95%, and state how the global batch size changes.

3. [code] **Bucket size.** ● Model bucket overlap ([Figure](#fig_ddp_overlap))
   by assuming a backward pass of duration $t_b$ releases $n$ equal buckets at
   times $i\,t_b/n$ ($i = 1, \ldots, n$), and each bucket's allreduce takes
   $\alpha + \tau/n$ sequentially, where $\tau = S\,\beta_\textrm{link}$.
    1. Show that the exposed communication after the backward pass finishes is
       $$t_{\textrm{exposed}}(n) = \max\Bigl(\alpha + \frac{\tau}{n},\;
       n\alpha + \tau - \frac{n-1}{n}\,t_b\Bigr),$$
       and find the optimal $n$ when $\tau < t_b$ versus $\tau > t_b$.
    1. Sweep `bucket_cap_mb` in `DDP` from 1 MB to 100 MB at $k = 2$ and
       compare the measured exposed communication against the model.
   <a id="ex_mgp-buckets"></a>

4. [code] **Synchronized batch normalization.** ● The one-step check of
   [subsec_mgp-production](#subsec_mgp-production) showed that DDP normalizes each shard with
   local statistics by default.
    1. Convert `model` in `CHECK_DDP` with
       `nn.SyncBatchNorm.convert_sync_batchnorm` before wrapping in `DDP` and
       repeat the check. Which single-GPU reference does it match now?
    1. Count the extra collectives per step added by `SyncBatchNorm`, measure
       `step_time` at $k = 2$ and $k = 4$, and explain why their time exceeds
       their byte volume times $\beta_\textrm{link}$.
   <a id="ex_mgp-syncbn"></a>

[Discussions](https://d2l.discourse.group/t/36792)
