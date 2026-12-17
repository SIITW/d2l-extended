<a id="sec_lm_collectives"></a>

# Collective Communication at Scale

Whenever our four GPUs exchanged gradients, we called one function,
`all_reduce`, and imagined one algorithm behind it, the ring of
[subsec_mg-ring](../chapter_computational-performance/multiple-gpus.md#subsec_mg-ring). In [sec_lm_server_paths](server-paths.md#sec_lm_server_paths) we went a step
further and summarized the whole call by two fitted numbers, a latency and a
bandwidth: a fixed time for small messages and a rate for large ones. The
two numbers served us well. A good fit makes it easy to forget that
somebody decided what was being fitted.

That somebody is the library. NCCL, which carries out the all-reduces of
PyTorch on GPUs, knows several algorithms for the operation and several ways
of handing a block of bytes from one GPU to the next. It chooses among them
anew for every call, by the size of the message and the wiring of the
machine. A postal service treats a postcard and a shipping container
differently for the same reason: what is dispatched quickest is seldom what
moves the most per hour. We never saw the choice, because it was always made
for us. Which alternatives does the library have, and does it choose well?
On four GPUs not much depends on the answer. On a thousand, as we shall
compute, the choice decides whether a small all-reduce takes a fraction of a
millisecond or twenty milliseconds, and a training step may issue such a
call for every layer.

We need no cluster to see that the question is a real one. Two observations
come from *the box*, as this chapter calls the machine this book is built
on, four RTX 4090 cards in one PCIe server ([Figure](../chapter_computational-performance/hardware.md#fig_pcie_topology)).
The next cell prints them from a recorded run that we take apart later in
this section.

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```python
import collections
import heapq
import itertools
import pandas as pd
from torch import distributed as dist
```

```python
n = torch.cuda.device_count()  # sizes the live checks below
ab = d2l.box_alpha_beta()  # sec_lm_server_paths' all-reduce on all cards
d2l.coll_symptoms(d2l.hw_box_log('box-coll'), ab)
```

The first line concerns a message of 128 KiB. Left to itself, NCCL ran it
with a combination that we write Ring/LL, and needed 99 µs. Forced to use
another combination, Ring/Simple, it needed 82. (LL stands for low latency;
we meet both protocols below.) The second line gives two bus bandwidths for
Ring/Simple, in the convention of [subsec_lm_hw_box_collectives](server-paths.md#subsec_lm_hw_box_collectives)
under which a ring all-reduce reads as the rate of one link. NCCL assumes 24
GB/s when it decides. The line that [sec_lm_server_paths](server-paths.md#sec_lm_server_paths) fitted to
large messages, for which NCCL runs Ring/Simple, has 2.4. So the library
chooses, its choice is not always the fastest, and it decides from a
description of our machine that is wrong by a factor of ten. Whether the
choice was really the slower one will need more care than one pair of
timings, as we shall see. The question stands in any case.

Our tool is a count. The time of a collective is a number of steps times
the latency of one step, plus the bytes that its busiest link has to carry
divided by the rate of that link. An *algorithm* fixes the steps and the
bytes. A *protocol*, the convention by which one GPU learns that the bytes
of another have arrived, fixes the latency of a step and takes a share of
the rate. The library keeps a table of both and picks the pair with the
smallest predicted time. We count steps and bytes for four algorithms, look
at the protocols and at what a collective occupies on a GPU, and then test
NCCL's choice on the box. [sec_lm_networks](networks.md#sec_lm_networks) computed its ratios of
communication to computation for a ring that runs at the rate of its links.
Here we find out what a library runs instead.

<a id="subsec_lm_hw_coll_algos"></a>

## Algorithms

To compare algorithms we need a few letters. A *rank* is one participant of
a collective, for us one GPU together with the process that drives it. We
write $G$ for the number of ranks. It is the $k$ of
[sec_lm_server_paths](server-paths.md#sec_lm_server_paths), renamed because a cluster needs two more
counts: $n$ *nodes*, as its servers are called, with $g$ GPUs each, so that
$G = ng$. As before, every rank contributes a message of $S$ bytes, and a
link carries $\beta$ bytes per second in each direction. The latency
$\alpha$ needs a word of care. From here on it is the latency of a single
step from one rank to the next. The latency that a fit reports for a whole
call, as in [sec_lm_server_paths](server-paths.md#sec_lm_server_paths), contains one such $\alpha$ for
every step of the algorithm.

The method is the same for every algorithm. We count the steps that have to
follow one another, because each of them costs one $\alpha$. And we count
the bytes that the busiest rank sends, because they all pass through one
link of rate $\beta$. The rest of this subsection is this count, done four
times.

The ring we counted in [subsec_mg-ring](../chapter_computational-performance/multiple-gpus.md#subsec_mg-ring), and with a latency in
[subsec_lm_hw_box_collectives](server-paths.md#subsec_lm_hw_box_collectives). It runs a reduce-scatter and an
all-gather of $G - 1$ steps each, and in every step each rank passes $S/G$
bytes to its neighbor. Hence

<a id="eq_lm_hw_ring_time"></a>

$$
T_\textrm{ring} = 2(G-1)\Bigl(\alpha + \frac{S}{G\beta}\Bigr)
= 2(G-1)\,\alpha + \frac{2(G-1)}{G}\,\frac{S}{\beta}.
$$

The second term is as small as it can be when the GPUs do the adding
themselves ([Patarasuk and Yuan 2009](../references.md#bib-Patarasuk-Yuan-2009)): no rank sends more than $2S$ bytes,
however many ranks there are. The first term is the trouble. On four GPUs
the ring has six steps. On 1,024 GPUs it has 2,046, and at 10 µs per step
the first 20 ms pass whatever the size of the message.

A tree has fewer steps. Arrange the ranks as a binary tree. The leaves send
their data to their parents, every parent adds what it receives to its own
data and sends the result upward, and the root ends up with the sum, which
then travels down the same edges. If a leaf is $d$ hops from the root, the
round trip takes $2d$ steps, and $d$ is about $\log_2 G$: 20 steps for 1,024
ranks, where the ring had 2,046. The bytes are another matter. If every rank
waits for a whole message before it sends anything, each hop carries all $S$
bytes, one hop after the other, and the transfer takes $2d\,S/\beta$. This
was the tree of [subsec_lm_hw_box_collectives](server-paths.md#subsec_lm_hw_box_collectives). Two refinements
repair it ([Sanders et al. 2009](../references.md#bib-Sanders-Speck-Traff-2009)), and NCCL has used both since its
version 2.4.

The first is *pipelining*. The message is cut into small chunks, and a rank
forwards a chunk as soon as it has added it. All levels of the tree are then
at work at the same time, and the transfer is as long as the busiest rank
needs, whatever the depth. Which rank is the busiest? A rank with two
children. On the way up it receives $S$ bytes from each child and sends $S$
to its parent. On the way down it receives $S$ and sends $S$ to each child.
That makes $3S$ bytes in each direction of its link. A leaf sends $S$ and
receives $S$. About half of the ranks of a binary tree are leaves, and their
links stand idle two thirds of the time.

The second refinement puts the idle links to work. Build a second tree in
which the roles are exchanged, so that every leaf of the first tree is an
inner rank of the second, and send one half of the message through each. A
rank then moves $\tfrac{3}{2}S$ bytes as an inner rank of one tree and
$\tfrac{1}{2}S$ as a leaf of the other, $2S$ in each direction, and

<a id="eq_lm_hw_tree_time"></a>

$$
T_\textrm{tree} = 2d\,\alpha + \frac{2S}{\beta}.
$$

This is the *double binary tree*. Compare the two formulas. Per byte the
tree is slightly worse than the ring, by the factor $G/(G-1)$. In latency it
is better by the factor $(G-1)/d$, and that factor is large.

One detail of NCCL's trees matters for $d$. Inside a node NCCL does not
branch. The $g$ GPUs of a node form a chain, and only the ends of the chains
are joined into a binary tree across the nodes. A leaf is then
$d = (g - 1) + \lceil \log_2 n \rceil$ hops from the root.
`tree_allreduce_time` computes $d$ in this way, with one latency for the
hops inside a node and another for the hops between nodes.

```python
def ring_allreduce_time(S, G, alpha, beta):  #@save
    """Seconds of a ring all-reduce of S bytes on G ranks: 2 (G - 1)
    steps, each sending S / G bytes over a link of beta bytes/s and paying
    alpha seconds of latency."""
    return 2 * (G - 1) * (alpha + S / (G * beta))

def tree_allreduce_time(S, n, g, a_in, a_out, beta, pipelined=True):  #@save
    """Seconds of a double-binary-tree all-reduce of S bytes across n
    nodes whose g GPUs form a chain: a leaf is g - 1 hops (latency a_in)
    plus ceil(log2 n) hops (a_out) from its root, paid up and down.
    Pipelined in small chunks, every rank sends 2 S bytes in all;
    unpipelined (one tree), every hop carries the whole message."""
    up = math.ceil(math.log2(n))
    latency = (g - 1) * a_in + up * a_out
    if pipelined:
        return 2 * latency + 2 * S / beta
    return 2 * (latency + (g - 1 + up) * S / beta)
```

<a id="subsec_lm_hw_ring_tree"></a>

### Ring against Tree

Which of the two is faster depends on the size of the message, and we can
say where they change places. Subtract [Eq.](#eq_lm_hw_tree_time) from
[Eq.](#eq_lm_hw_ring_time):

<a id="eq_lm_hw_ring_tree"></a>

$$
T_\textrm{ring} - T_\textrm{tree}
= 2\alpha\,(G - 1 - d) - \frac{2S}{G\beta}.
$$

The tree saves $2(G - 1 - d)$ steps, and the ring saves one part in $G$ of
the bytes. The difference vanishes at

$$
S^* = G\,\alpha\beta\,(G - 1 - d),
$$

and the tree is the faster algorithm for every message smaller than $S^*$.
It is instructive to read the three factors one by one. The product
$\alpha\beta$ is the half-bandwidth size of
[subsec_lm_hw_measure_links](server-paths.md#subsec_lm_hw_measure_links), the size of a message that spends as
long on a link as the latency of a step. The factor $G - 1 - d$ counts the
steps saved. The factor $G$ appears because the ring saves only one part in
$G$ of the bytes, so that a message has to be $G$ times larger before this
saving makes up for the extra steps. Together the factors grow about as
$G^2$: a cluster of twice the size has its crossover at four times the
message.

Let us put in numbers for 16 ranks behind NICs of 200 Gb/s, that is,
$\beta = 25$ GB/s, with $\alpha = 10$ µs, so that $\alpha\beta$ is 250 kB.
If every rank sits in a node of its own, the tree is binary with $d = 4$,
and $S^* = 16 \times 250\ \textrm{kB} \times 11 = 44$ MB. On two nodes of
eight GPUs NCCL's tree has $d = 7 + 1 = 8$, and $S^*$ falls to
$16 \times 250\ \textrm{kB} \times 7 = 28$ MB. In both cases we give every
hop the same rate and the same latency, inside a node and between nodes.
For the rate this does little harm, since both algorithms have to wait for
their slowest hops, which are the NICs. For the latency it is an
idealization, to which the exercises return. The cell computes both sizes
and asserts that the two time functions agree there.

```python
G, alpha, beta = 16, 10e-6, 25e9  # ranks, s, bytes/s (a 200 Gb/s NIC)
for n_nodes, g in ((16, 1), (2, 8)):  # one rank per node; two nodes of 8
    d = (g - 1) + math.ceil(math.log2(n_nodes))  # hops, leaf to root
    S_star = G * alpha * beta * (G - 1 - d)  # D1
    t = ring_allreduce_time(S_star, G, alpha, beta)
    assert math.isclose(
        t, tree_allreduce_time(S_star, n_nodes, g, alpha, alpha, beta))
    print(f'{n_nodes} x {g}: d = {d}, S* = {S_star / 1e6:.0f} MB (ring = '
          f'tree = {t * 1e3:.2f} ms there)')
```

On 16 ranks the two algorithms change places at a few tens of megabytes,
where either of them takes two to four milliseconds. Below that size the
tree is faster, above it the ring. Since $S^*$ grows with the square of the
number of ranks, the territory of the ring shrinks quickly as a cluster
grows (exercise [Exercise](#ex_lm_hw_coll-crossover)). For 1,024 ranks in nodes
of eight the same count gives $d = 14$ and an $S^*$ of about 260 GB, and
hardly any call of a training step sends a message of that size. It was for
such clusters that NCCL acquired its trees. The ring is an algorithm for few
ranks and large messages.

<a id="subsec_lm_hw_coll_hier"></a>

### Hierarchical and In-Network Reduction

Both formulas contain a single $\beta$. A cluster has two
([sec_lm_networks](networks.md#sec_lm_networks)): the links inside a node, NVLink where there is
one, and the NICs between the nodes, which are an order of magnitude slower.
What does a ring do with two kinds of link? A ring is a convoy. In every
step all ranks pass a segment to their neighbors at once, and the step is
over when the slowest of them has finished. In a ring through two nodes of
eight GPUs, fourteen of the sixteen edges stay inside a node and two cross
from one node to the other. The two set the pace for all sixteen, and the
fast links wait.

The *hierarchical all-reduce* avoids this by doing in three stages what the
ring does in one. First, the GPUs of each node run a reduce-scatter among
themselves, over the fast links. Afterwards GPU $i$ of a node holds the
node's sum for slice $i$ of the message, which is $S/g$ bytes. Second, the
GPUs with the number $i$ in all nodes all-reduce their slices with one
another. On a server built for training every GPU has a NIC of its own, and
NIC $i$ of every node is attached to the same switches, which together are
called rail $i$ ([subsec_lm_hw_fat_tree](networks.md#subsec_lm_hw_fat_tree)). The $g$ all-reduces of
the second stage therefore run side by side, each on its own rail. Third, an
all-gather inside each node distributes the finished slices. If the middle
stage is a ring over the $n$ nodes, the three stages take

<a id="eq_lm_hw_hier_time"></a>

$$
T_\textrm{hier} =
2(g-1)\Bigl(\alpha_\textrm{in} + \frac{S}{g\,\beta_\textrm{in}}\Bigr)
+ 2(n-1)\Bigl(\alpha_\textrm{out} + \frac{S}{g\,n\,\beta_\textrm{out}}\Bigr),
$$

with one latency and one rate for the links inside a node and another pair
for the NICs. The slow network now carries a message of $S/g$ per NIC, where
the ring pushed segments of the whole message through a single one. Each
node adds up before it sends.

How much is gained? Take the case that flatters the idea most: no latency,
and links inside the node so fast that the first term vanishes. A ring that
leaves every node through one NIC takes $2(G-1)S/(G\beta_\textrm{out})$, and
the ratio of the two times is

$$
\frac{T_\textrm{ring}}{T_\textrm{hier}}
= \frac{2(G-1)/G}{2(n-1)/(g\,n)} = \frac{G-1}{n-1}.
$$

For two nodes of eight this is 15, and as the number of nodes grows it falls
toward $g$. Two effects are multiplied in it. The $g$ NICs of a node work in
parallel, which accounts for a factor of $g$. And fewer bytes cross, because
a node sends its sum once, where the ring passes partial sums back and
forth. On two nodes the eight NICs together carry $S$ bytes in each
direction, against $\tfrac{15}{8}S$ through the one NIC of the ring. If a
node has a single NIC, its $g$ slices have to queue for it, and the first
effect is lost. `hier_allreduce_time` has an argument `rails` for this
case.

A fair objection: can a ring not use all eight NICs as well? It can. A
library may run $g$ copies of the ring side by side, each on one $g$-th of
the message and each in another order of the ranks, so that every copy
crosses between the nodes on a NIC of its own. NCCL does this, and we meet
the copies below under the name of channels. The first effect then belongs
to the ring as well. What the hierarchical all-reduce keeps is the second
effect, the $\tfrac{15}{8}$ of our two nodes, which tends to 1 as nodes are
added, and its smaller number of steps. The ratio $(G-1)/(n-1)$ is the gain
over a ring that is held to one NIC per node, and no more than that.

The last algorithm changes the rules. The bandwidth term of the ring is
optimal as long as only GPUs can add. A switch that adds does better. Every
GPU sends its $S$ bytes to the switch once, the switches add the streams as
they pass through and return the sum, and the whole operation takes

$$
T_\textrm{net} = \alpha + \frac{S}{\beta}.
$$

InfiniBand switches offer this under the name SHARP
([Graham et al. 2016](../references.md#bib-Graham-Bureddy-Lui-ea-2016)), and recent generations of NVSwitch offer
it inside a server or a rack, where NCCL calls the algorithm NVLS. The bytes
on the link of a GPU fall from $2(G-1)S/G$ to $S$, almost by half. This has
an amusing consequence for benchmarks. Bus bandwidth multiplies $S/t$ by
$2(G-1)/G$, so that a ring reads as the rate of its links
([subsec_lm_hw_box_collectives](server-paths.md#subsec_lm_hw_box_collectives)). Applied to a reduction in the
network, the same factor reports nearly twice the rate of the links. Nothing
is wrong with such a number except the belief that it measures a link.

```python
def hier_allreduce_time(S, n, g, a_in, b_in, a_out, b_out, rails=1):  #@save
    """Seconds of a hierarchical all-reduce on n nodes of g GPUs:
    reduce-scatter in the node, a ring all-reduce of each GPU's shard of
    S / g across the nodes, all-gather in the node. The g shards leave a
    node on its `rails` NICs (rails = g: one per GPU), each at b_out
    min(rails, g) / g."""
    intra = 2 * (g - 1) * (a_in + S / (g * b_in))  # both intra stages
    b_shard = b_out * min(rails, g) / g
    return intra + ring_allreduce_time(S / g, n, a_out, b_shard)

def sharp_allreduce_time(S, alpha, beta):  #@save
    """Seconds of an in-network all-reduce (SHARP, NVLS): each GPU sends S
    once to the switches and receives the reduced S once."""
    return alpha + S / beta
```

The next cell evaluates the three formulas for one all-reduce of 1 GB on two
nodes of eight GPUs. The NIC and the latency are those of the previous
example. Inside a node we assume the 300 GB/s per direction of NVLink 3,
quoted from the links table of [sec_lm_server_paths](server-paths.md#sec_lm_server_paths). All of the
numbers below are computed, and none of them is measured.

```python
n_nodes, g, S = 2, 8, 1e9  # two nodes of eight GPUs, one 1 GB all-reduce
b_in = d2l.links_table(show=False).loc['NVLink 3 (A100 SXM)',
                                       'gbs_per_dir'] * 1e9
flat = ring_allreduce_time(S, n_nodes * g, alpha, beta)  # through one NIC
hier = {rails: hier_allreduce_time(S, n_nodes, g, alpha, b_in, alpha, beta,
                                   rails) for rails in (g, 1)}
print(f'1 GB on {n_nodes} x {g}: flat ring through one NIC per node '
      f'{flat * 1e3:.0f} ms')
print(f'hierarchical: {hier[g] * 1e3:.0f} ms on {g} NICs per node '
      f'({flat / hier[g]:.1f}x), {hier[1] * 1e3:.0f} ms on one '
      f'({flat / hier[1]:.1f}x)')
limit = {n: ring_allreduce_time(S, n * g, 0, beta) / hier_allreduce_time(
    S, n, g, 0, math.inf, 0, beta, rails=g) for n in (2, 8, 64)}
print(f"alpha = 0, b_in = inf, on {', '.join(map(str, limit))} nodes: "
      + ', '.join(f'{x:.1f}x' for x in limit.values()) + f' (g = {g})')
t_net = sharp_allreduce_time(S, alpha, beta)
busbw = d2l.nccl_busbw_factor('all_reduce', n_nodes * g) * S / t_net
print(f'in-network: {t_net * 1e3:.0f} ms (flat ring {flat * 1e3:.0f} ms), '
      f'busbw {busbw / 1e9:.0f} GB/s on {beta / 1e9:.0f} GB/s links')
```

The ring through one NIC per node needs 75 ms. The hierarchical all-reduce
needs 11 ms when every GPU has its own NIC, which is 6.8 times less, and 46
ms when the node has a single one, 1.6 times less. The 6.8 falls short of
the ideal 15 because the stages inside the nodes are not instantaneous:
they take about half of the 11 ms. The cell also prints the ideal ratio
$(G-1)/(n-1)$ for 2, 8 and 64 nodes, on its way from 15 to $g = 8$. And the
ring in eight copies, one per NIC, of our objection? The cell does not print
it. By the same count it needs about 10 ms, no more than the hierarchical
all-reduce. On two nodes, what the hierarchical all-reduce saves on the NICs
it loses again in its stages inside the nodes.

The reduction in the network takes 40 ms, at a bus bandwidth of 47 GB/s on
links of 25. Look at the 40 ms once more. It is nearly four times the 11 ms
of the hierarchical all-reduce. Has the algorithm that needs special
switches lost to one that needs none? In this comparison it has, and the
reason is instructive. Our formula lets every GPU push its whole message
through its NIC. A switch that adds halves the bytes on a NIC. Adding
inside the node first divides them by $g$. Clusters therefore do both: the
GPUs of a node add first, and the switches add what the nodes send. NCCL's
algorithms for SHARP, which it calls CollNet, work in this way.

One collective remains, the all-to-all of expert parallelism
([subsec_lm_hw_bisection](server-paths.md#subsec_lm_hw_bisection)), and between nodes it meets the rails in
an awkward way. A fraction $g/G$ of what a GPU sends stays in its own node.
The rest leaves through its NIC. But GPU $i$ of one node and GPU $j$ of
another are attached to different rails, so a message between them has to
change rails somewhere. It can do so in the upper level of the network,
where the rails meet. Since version 2.12 NCCL prefers the route that
[subsec_lm_hw_fat_tree](networks.md#subsec_lm_hw_fat_tree) described for rail-only networks, and calls
it PXN: the sender first hands the bytes over NVLink to GPU $j$ of its own
node, whose NIC is on the right rail, and the message then stays on one
rail. The detour through a neighbor is the shorter way. On either route a
NIC carries $(1 - g/G)\,S$ bytes in each direction, which on a large cluster
is nearly the whole message, and `d2l.a2a_inter_node_time` turns this count
into a time. With the ring and the hierarchical forms above, it is what
[chap_lm_parallelism](../chapter_lm-parallelism/index.md#chap_lm_parallelism) uses to compute the communication time of
each parallel axis.

<a id="subsec_lm_hw_coll_sim"></a>

### Simulation of the Closed Forms

The formulas rest on counting, and counting assumes things: that latency and
transfer simply add, that the busiest rank is never kept waiting, that the
chunks of two trees do not get in each other's way. Before we let the
formulas decide anything, we check them against a simulation that assumes
none of this and moves every message individually. The check concerns our
arithmetic. It says nothing about any hardware.

The simulation needs the trees themselves. NCCL derives its first tree from
the binary digits of the rank. On eight ranks, rank 0 is the root, rank 4 is
its only child, ranks 2 and 6 are the children of rank 4, and the odd ranks
are the leaves, three hops from the root. The second tree is the mirror
image, with rank $7 - r$ in the place of rank $r$, so that the even ranks
become the leaves. For an odd number of ranks the second tree is shifted by
one rank instead. `double_binary_tree` returns both trees as maps from a
rank to its parent.

```python
def double_binary_tree(G):  #@save
    """NCCL's two trees over G ranks as {rank: parent} dicts (None at the
    root). In the first, the odd ranks are leaves; the second mirrors it
    (even G) or shifts it by one (odd G), so that every leaf of one tree
    is interior in the other."""
    def tree(rank_at):  # rank_at(position) -> rank
        parent = {}
        for p in range(G):
            bit = p & -p  # the lowest set bit: p's level in the tree
            up = None if p == 0 else (p ^ bit) | (bit << 1)
            if up is not None and up >= G:
                up = p ^ bit
            parent[rank_at(p)] = None if up is None else rank_at(up)
        return parent
    second = (lambda p: G - 1 - p) if G % 2 == 0 else (lambda p: (p + 1) % G)
    return tree(lambda p: p), tree(second)
```

The rules of the simulator are few. All ranks hang off one ideal switch.
Every rank has one port for sending and one for receiving, each of rate
$\beta$. A message occupies the port of its sender and the port of its
receiver for the same time, its bytes divided by $\beta$, and arrives
$\alpha$ later. A port serves one message at a time, the lowest chunk first.
The ring moves one segment of $S/G$ bytes per rank and step, as the formula
counts it. The tree cuts each half of the message into chunks and sends
every chunk from the leaves up one of the two trees and from the root down
again.

```python
def sim_collective(topo, algo, S, chunks):  #@save
    """Seconds of an all-reduce of S bytes, simulated message by message.
    Every rank has a sending and a receiving port of topo['beta'] bytes/s;
    a port serves its waiting messages lowest chunk first, a message
    passes both ports at once and arrives topo['alpha'] s later. 'ring':
    2 (G - 1) steps of one S / G segment; 'tree': each half of S, cut into
    chunks, is reduced up one of the two trees and broadcast down it."""
    import heapq, itertools  # not in the d2l library preamble
    G, alpha, beta = topo['G'], topo['alpha'], topo['beta']
    Msg = collections.namedtuple('Msg', 'src dst nbytes chunk tag')
    tick, events, free, waiting = itertools.count(), [], {}, {}
    def at(t, *event):
        heapq.heappush(events, (t, next(tick), event))
    def serve(t, port):  # start the next waiting message if the port is idle
        if waiting.get(port) and free.get(port, 0.0) <= t:
            msg = heapq.heappop(waiting[port])[2]
            free[port] = t + msg.nbytes / beta
            at(free[port], 'port free', port, msg)
            if port[0] == 'out':  # cut-through: the receiver starts too
                offer(t, ('in', msg.dst), msg)
    def offer(t, port, msg):  # queue msg at port, ordered by its chunk
        heapq.heappush(waiting.setdefault(port, []),
                       (msg.chunk, next(tick), msg))
        serve(t, port)
    def send(t, *fields):  # fields: src, dst, nbytes, chunk, tag
        msg = Msg(*fields)
        offer(t, ('out', msg.src), msg)
    trees = double_binary_tree(G)
    kids = [{r: [c for c in tr if tr[c] == r] for r in tr} for tr in trees]
    def reduced(t, k, r, j):  # chunk j of tree k is summed at rank r
        for dst in kids[k][r] if trees[k][r] is None else [trees[k][r]]:
            send(t, r, dst, S / 2 / chunks, j,
                 (k, 'down' if trees[k][r] is None else 'up'))
    if algo == 'ring':
        for r in range(G):
            send(0.0, r, (r + 1) % G, S / G, 0, 0)  # tag: the step
    else:
        for j, k in itertools.product(range(chunks), range(2)):
            for r in trees[k]:
                if not kids[k][r]:  # a leaf starts chunk j up its tree
                    reduced(0.0, k, r, j)
    got, end = collections.Counter(), 0.0
    while events:
        t, _, (kind, port, msg) = heapq.heappop(events)
        if kind == 'port free':
            serve(t, port)
            if port[0] == 'in':
                end = max(end, t + alpha)
                at(t + alpha, 'arrived', None, msg)
            continue
        if algo == 'ring':  # tag: the step
            if msg.tag + 1 < 2 * (G - 1):
                send(t, msg.dst, (msg.dst + 1) % G, msg.nbytes, msg.chunk,
                     msg.tag + 1)
            continue
        k, way = msg.tag  # tree k, 'up' or 'down'
        if way == 'down':
            for c in kids[k][msg.dst]:
                send(t, msg.dst, c, msg.nbytes, msg.chunk, msg.tag)
        else:
            got[k, msg.dst, msg.chunk] += 1
            if got[k, msg.dst, msg.chunk] == len(kids[k][msg.dst]):
                reduced(t, k, msg.dst, msg.chunk)
    return end
```

A formula of two terms is most likely to fail where the terms are equal, so
we test there and far away on either side. We take 4 to 32 ranks, each in a
node of its own, so that the trees are binary and $d = \lceil \log_2 G
\rceil$. For the tree the two terms are equal at the *balance size*
$S_b = d\,\alpha\beta$, which lies between 0.5 and 1.25 MB here. The cell
simulates ring and tree at $0.01\,S_b$, at $S_b$ and at $100\,S_b$, with
1,000 chunks per half, and tabulates by how many percent the simulated time
deviates from the formula.

```python
factors = (0.01, 1, 100)  # S / S_b: far below, at and far above balance
closed_form = {
    'ring': lambda S, G: ring_allreduce_time(S, G, alpha, beta),
    'tree': lambda S, G: tree_allreduce_time(S, G, 1, alpha, alpha, beta)}
cols = [f'{f:g} S_b (%)' for f in factors]
rows = []
for G in (4, 8, 16, 32):
    d = math.ceil(math.log2(G))  # depth of NCCL's binary tree
    S_b, topo = d * alpha * beta, d2l.sim_topology(G, alpha, beta)
    for algo, model in closed_form.items():
        rows.append([G, algo] + [100 * (sim_collective(
            topo, algo, f * S_b, chunks=1000) / model(f * S_b, G) - 1)
            for f in factors])
err = pd.DataFrame(rows, columns=['G', 'algo'] + cols)
err[cols] = err[cols].round(1) + 0.0  # + 0.0: no '-0.0' in the table
d2l.show_table(err, digits=dict.fromkeys(cols, 1), width=79)
d2l.sim_summary(err)  # claim C1, read from the table
assert (err[err.algo == 'ring'][cols].abs() < 1e-6).all().all()  # exact
assert (err[[cols[0], cols[-1]]].abs() < 1).all().all()  # C1: far from S_b
assert (err[cols] < 1).all().all()  # C1: less than 1% above the closed form
```

The ring agrees with [Eq.](#eq_lm_hw_ring_time) to the last digit, as it
must: the simulator performs the very steps that the formula counts. The
tree agrees to within half a percent wherever one of its two terms
dominates. At the balance size it does not agree. There the simulated tree
is faster than [Eq.](#eq_lm_hw_tree_time), by a quarter on 4 ranks and by
8, 12 and 5 percent on 8, 16 and 32. It is never slower by more than 0.3%.

We can at least say between which limits the time has to lie. No
all-reduce on these trees is faster than the larger of the two terms: the
busiest port has $2S$ bytes to move, and some chunk has to climb $d$ hops
and come down again. The formula charges the sum of the two terms, as if
none of the latency could pass while the busiest port is still at work. The
larger term and the sum differ by a factor of two when the terms are equal
and by next to nothing when one of them dominates, and this is the pattern
of the table. Where between the two limits the simulated
time falls does not change in any regular way with the number of ranks, and
this part we have not worked out. For the use we make of the formula the
result is reassuring: it is accurate where one term dominates, and in
between it errs on the pessimistic side. The number of chunks matters as
well, and exercise [Exercise](#ex_lm_hw_coll-chunks) takes it up.

<a id="subsec_lm_hw_protocols"></a>

## Protocols

An algorithm says which rank sends what to whom. It does not say how the
receiving rank learns that the bytes have come, and this is less trivial
than it sounds. Two GPUs communicate through a buffer that one of them
writes and the other reads, and nothing interrupts the reader when the
writer is done. The reader's threads have to keep looking. If they read too
early, they add stale bytes to the sum, and no error message will say so. A
protocol is the convention that tells the reader when the buffer is safe to
read. NCCL has three ([Hu et al. 2025](../references.md#bib-Hu-Shen-Bonato-ea-2025)).

*Simple* sends the data and the signal separately. The sender writes a large
block and afterwards advances a counter, which the receiver watches. In
between it has to make sure that the block is visible before the counter is,
by a memory fence, an instruction that waits until all earlier writes have
completed. Nothing but data crosses the link, so Simple runs at the full
rate of the path. The fence and the size of the blocks make it the protocol
with the highest latency per step.

*LL*, for low latency, sends the data and the signal together. The buffer is
divided into lines of 8 bytes, of which 4 hold data and 4 hold a flag, and a
line is written by a single store. The receiver reads a line and sees from
the flag whether it is the line it has been waiting for. LL needs no fence
and no counter, and its latency is the lowest of the three. But half of
everything that crosses the link is flags, so LL reaches half of the rate at
best.

*LL128* does the same with lines of 128 bytes, 120 of data and 8 of flag.
This promises a low latency at fifteen sixteenths of the full rate, and one
may wonder why the other two protocols exist. The catch is the single store.
A line of 128 bytes has to arrive whole and in order, which NVLink
guarantees and PCIe does not. NCCL therefore enables LL128 only where the
GPUs are joined by NVLink. [Table](#tab_lm_hw_protocols) puts the three side
by side.

<a id="tab_lm_hw_protocols"></a>

**Table.** NCCL's three protocols: what crosses the link, how much of it is data, and where NCCL enables the protocol.

| protocol | unit on the link | data in a unit | latency of a step | enabled |
|---|---|---|---|---|
| Simple | a block, then a counter | all of it | highest | everywhere |
| LL | a line of 8 bytes | 4 bytes, one half | lowest | everywhere |
| LL128 | a line of 128 bytes | 120 bytes, 15/16 | low | where the links are NVLink |

Small messages should therefore travel by LL and large ones by Simple, with
LL128 between them where it is allowed. The latency of a step, moreover,
belongs to the protocol as much as to the link, so that an $\alpha$ is the
property of a pair of algorithm and protocol. We write such a pair as
Ring/LL or Tree/Simple. The single latency that
[sec_lm_server_paths](server-paths.md#sec_lm_server_paths) fitted to each collective described whichever
pairs the library happened to choose along the sweep.

A warning is in order. The environment variable `NCCL_PROTO` forces a
protocol on any machine, LL128 included, and NCCL's documentation states
that enabling LL128 where the hardware does not support it can corrupt data.
Further below we force it on the box all the same, because a measurement may
take risks that a training job may not. We mark its curves as disabled, and
we never count it as a choice. An all-reduce that is fast and sometimes
wrong is of no use to anybody.

<a id="subsec_lm_hw_channels"></a>

## Channels and SMs

So far a collective was traffic on links. On the GPU it is a program. When
PyTorch calls `all_reduce`, NCCL launches a kernel on every GPU, and the
kernel runs on the SMs, the streaming multiprocessors that also run every
matrix product ([subsec_hw-gpu](../chapter_computational-performance/hardware.md#subsec_hw-gpu)). Its threads load numbers from the
tensor and from the buffer of the incoming link, add them, and store the
result into the buffer of the outgoing link. We have met this kernel
already. On the box, its copies through a shared buffer in host memory, and
not the PCIe links, hold NCCL to a few GB/s
([subsec_lm_hw_box_collectives](server-paths.md#subsec_lm_hw_box_collectives)).

One ring or one pair of trees does not keep a fast link busy, and it cannot
make use of several NICs. NCCL therefore runs several copies of an algorithm
side by side. Each copy is a *channel*. A channel has its own order of the
ring or its own trees, its own slice of the message, its own buffers, and
its own block of threads on the GPU. These are the copies of the ring that
we held against the hierarchical all-reduce. More channels move more bytes
per second. They also take SMs and memory bandwidth away from whatever else
the GPU is doing, which during training is the backward pass. We saw the
effect in [sec_multi_gpu_concise](../chapter_computational-performance/multi-gpu-practice.md#sec_multi_gpu_concise), where the computation slowed down
while an all-reduce ran beside it, and it is the reason why
[chap_lm_parallelism](../chapter_lm-parallelism/index.md#chap_lm_parallelism) cannot treat communication that overlaps with
computation as free. NCCL is accordingly sparing with channels: a small
message gets few of them, and only a large one gets them all.

How many channels are there, in which order do they visit the ranks, and
over which transport? NCCL says so itself when the environment variable
`NCCL_DEBUG=INFO` is set. Its log is long. `nccl_info` runs a short sweep of
all-reduces with the variable set and condenses the log to a few lines. The
cell runs on your machine and describes your machine. The output below is
that of the box.

```python
info = d2l.nccl_info(gpus=tuple(range(min(n, 4))))  # NCCL_DEBUG=INFO, digested
```

Take the lines in turn. The transport between the ranks is `SHM`, a shared
buffer in host memory, as [sec_lm_server_paths](server-paths.md#sec_lm_server_paths) found. There are
four channels, and each runs its ring in the order 0, 1, 2, 3. The tree of
the first channel is the chain 3, 2, 1, 0: inside one node, as we said,
NCCL's tree does not branch. This limits what the box can show. With
$d = G - 1 = 3$ the tree has as many steps as the ring,
[Eq.](#eq_lm_hw_ring_tree) gives $S^* = 0$, and the crossover of ring and
tree cannot appear on a single node.

Then comes NCCL's own model of the machine, a latency and a bandwidth for
every pair that it is prepared to use. The output calls it the tuner's
model, a name that we explain in a moment. `nccl_info` converts the
bandwidths to bus bandwidths, so that they compare with our fits. Read the
model against what we know. The LL128 pairs are disabled, as they should be
on a machine without NVLink. Ring/LL is credited with half the bandwidth of
Ring/Simple, 12 against 24 GB/s, and with less than a third of its latency,
which is the account of the two protocols that we have just given. And the
tree pairs are credited with far less bandwidth than the ring pairs, 4.3
against 12 GB/s under LL and 16.5 against 24 under Simple, at latencies of
the same order. If one works through the table, no message size remains at
which a tree comes out first. Accordingly NCCL ran rings throughout the
sweep: Ring/LL up to 128 KiB and Ring/Simple from 512 KiB. The sizes of this
sweep are a factor of four apart, so the change lies somewhere between the
two.

<a id="subsec_lm_hw_tuner"></a>

## The Tuner

We can now say how NCCL chooses. When a process group is created, NCCL
explores the machine: the PCIe tree, the NVLinks and the NICs of
[sec_lm_server_paths](server-paths.md#sec_lm_server_paths). It searches for the rings and trees with the
best links, and from what it finds it fills in the table that we have just
read, for the all-reduce and for every other collective. Then, at every
call, it computes

$$
t = \textrm{latency} + \frac{\textrm{size}}{\textrm{bandwidth}}
$$

for each enabled pair and takes the pair with the smallest $t$. This part of
NCCL is called the *tuner*. Its formula is the line of
[subsec_lm_hw_measure_links](server-paths.md#subsec_lm_hw_measure_links) once more, used this time to decide and
not to describe.

Let us redo one of its decisions by hand. The formula wants bandwidths in
bytes of message per second, which are the bus bandwidths of the log divided
by $2(G-1)/G = 1.5$: 8 GB/s for Ring/LL and 16 GB/s for Ring/Simple. The two
predicted times are equal at

$$
S = \frac{(43 - 13)\ \mu\textrm{s}}
{1/(8\ \textrm{GB/s}) - 1/(16\ \textrm{GB/s})} = 480\ \textrm{kB},
$$

or about 470 KiB, between the 128 and the 512 KiB at which we saw the choice
change.

Where do the entries of the table come from? NCCL times nothing when it
starts. It computes every entry from constants that describe classes of
links and the three protocols. The table is a model of the machine, and our
opening cell showed how far a model can be from a machine: 24 GB/s assumed,
2.4 delivered. Does the choice suffer?

<a id="subsec_lm_hw_forced_pairs"></a>

### Forced Pairs

There is a direct way to find out. The environment variables `NCCL_ALGO` and
`NCCL_PROTO` take the decision away from the tuner and force one pair for
all sizes. We run the all-reduce on the four cards of the box from 8 bytes
to 256 MiB in factors of two, once as NCCL chooses and once for each of the
six pairs of Ring or Tree with LL, LL128 or Simple. If the tuner is right,
the default is nowhere slower than the best forced pair.

Forcing can go wrong in ways that a timing does not show. NCCL may refuse a
pair, hang, return wrong sums, or silently run another pair than the one
requested. Every pair is therefore first run once with the log switched on
and with a check of its results, and a pair that fails is dropped and named
in the output. On the box all six pass. For the two LL128 pairs this proves
little, given the warning above, and the plot draws them dashed and labels
them "off".

As everywhere in this chapter, the cell shows a recorded run, the median of
three separate processes, and repeats a few points on your machine as a live
check ([subsec_lm_hw_measure](accelerator-design.md#subsec_lm_hw_measure)). The plot shows the time of every
forced pair divided by the time of the default. The default is thus the bold
line at 1, and a curve below 1 is a pair that was faster. The dotted
vertical line marks the size at which forced Ring/Simple overtakes forced
Ring/LL.

```python
pairs = d2l.nccl_algo_proto_sweeps('box')  # every NCCL_ALGO x NCCL_PROTO
d2l.plot_algo_crossover(pairs)
units = d2l.protocol_order(pairs)  # Ring/LL at 8 B, Ring/Simple at 256 MiB
assert (units > -3).all()  # C2: neither size clearly the other way round
```

The plot has three regions. On the left, below a few kilobytes, no forced
pair comes near the default. All of them take 1.3 to 1.6 times as long,
including Ring/LL, the very pair that the default uses there. This should
not happen: a Ring/LL that was forced and a Ring/LL that was chosen ought to
be the same program. Either forcing changes more than the pair, or small
messages on this machine take one of two times from one process to the next
and the default drew the shorter one. We have not traced which, and until it
is traced, a curve away from 1 is no verdict on the tuner. On the right,
from a few tens of megabytes, all pairs lie within a tenth of the default:
for large messages on this machine neither the algorithm nor the protocol
matters. The differences are in the middle, between a few kilobytes and a
few megabytes. There the curves step up and down, and one pair, Tree/Simple,
needs more than three times as long as the default near 1 MiB.

The live check, the first line of the output, does not reassure. One of its
nine points differs from the recorded run by 42%. This is a difference
between two runs of the same configuration, and it is as large as the gap
on the left of the plot. Timings of this kind move from one session to the
next. Every comparison below is therefore made within the recorded session
and in units of that session's own noise.

The other two lines test what the protocols led us to expect, LL ahead for
the smallest message and Simple for the largest. A gap between two pairs is
measured in *noise units*. One unit is the larger of the two pairs' median
absolute deviations over the three processes, and at least 2% of the faster
time. A gap of fewer than three units we call noise. (For the verdict on
the tuner we shall have to enlarge the unit.) At 8 bytes Ring/LL needs 36 µs
and Ring/Simple 38. At 256 MiB Ring/Simple needs 169 ms and Ring/LL 174.
Both gaps have the expected sign, and both are within noise. On the box the
two protocols differ in the middle of the plot and hardly at all at its
ends.

To put numbers on the pairs, we fit each of them as
[subsec_lm_hw_box_collectives](server-paths.md#subsec_lm_hw_box_collectives) did: a latency $\alpha$ of the whole
call from the messages of up to 64 KiB, and $\beta$, as a bus bandwidth,
from those of 4 MiB and more, with 95% intervals over the three processes.
Two fits predict where two pairs change places, in the same way as the two
rows of the tuner's table did. Ring/Simple should overtake Ring/LL at

$$
S_\times = \frac{\alpha_\textrm{Simple} - \alpha_\textrm{LL}}
{\phi\,\bigl(1/\beta_\textrm{LL} - 1/\beta_\textrm{Simple}\bigr)},
\qquad \phi = \frac{2(G-1)}{G}.
$$

The numerator is the latency that Simple loses on every call, and the
denominator is the time per byte that it gains. The cell prints the fits,
this prediction, and the measured crossover that the dotted line marks.

```python
fits = d2l.fit_pairs(pairs)
d2l.show_pair_fits(fits)
```

Look at the bandwidths first. Every pair, whatever its algorithm and its
protocol, settles between 2.1 and 2.5 GB/s. NCCL's table gave LL half the
bandwidth of Simple. Measured, the two ring pairs have 2.31 and 2.34 GB/s,
and their intervals overlap. This is the finding of
[sec_lm_server_paths](server-paths.md#sec_lm_server_paths) once more. There the kernel's copies through
the shared buffer in host memory set the rate of the default. The equal
plateaus suggest that the same copies set the rate of every pair, and that
the overhead of a protocol disappears behind them. The latencies are closer
together than the table's as well. The forced pairs have 31 to 39 µs, and
Ring/LL is about 5 µs ahead of Ring/Simple where the table promised 30. The
default has a lower latency than any forced pair, which is the left region
of the plot in one number.

Now the crossover. Measured, Ring/Simple overtakes Ring/LL at 87 KiB. The
fits predict 600 KiB, seven times too much. The reason is in the formula.
Its numerator is a difference of 5 µs between two latencies, and its
denominator is the difference between two inverse bandwidths that agree to
about one percent. Worse, the interval of Ring/LL's bandwidth, 2.21 to 2.42
GB/s, contains that of Ring/Simple, so the data do not even determine the
sign of the denominator. By these fits the two lines might cross almost
anywhere, or nowhere (exercise [Exercise](#ex_lm_hw_coll-fits)). The last line
of the output shows the same weakness from another side. Between 16 KiB and
1 MiB each fit misses its own measurements by tens of percent, by up to 78%
for Ring/LL, while the two fitted lines differ from each other by 11% at
most. The fits err by more than they differ.

The fitted line of one pair is a good summary of that pair: it gives its
latency and its plateau. The difference of two nearly equal lines is not a
good summary of anything. A model can describe each of two pairs well at
both ends of the sweep and still be unable to say where one overtakes the
other. Where the two pairs change places on the box is settled by the steps
of the curves in the middle of the plot, and a straight line has no steps.

We return to the question: is the default right? The left region of the plot
told us how the test has to be set up. We compare forced runs with forced
runs. At every size the forced copy of the pair that NCCL chose there meets
the best other forced pair among those that the tuner enables. The noise
unit grows accordingly. It is now the largest of three quantities: the
median absolute deviations of the two times, 2% of the time, and the *cost
of forcing* at that size, by which we mean the difference between the
default and the forced copy of its own choice. The name claims more than we
know, since the difference may belong to the process and not to the
forcing. As a yardstick it serves in either case.

```python
regret = d2l.tuner_regret(pairs)
```

Forcing NCCL's own choice costs 7% in the median and 49% at 64 bytes, which
is the left region of the plot once more. With the unit enlarged by this
cost, no enabled pair beats NCCL's choice by more than three noise units at
24 of the 26 sizes. Of the two exceptions the output names the one with the
largest gap, and it is the size of our opening cell. At 128 KiB, with both
pairs forced, Ring/Simple is 15% faster than Ring/LL, about seven noise
units. The last line of the output explains the miss. NCCL's table changes
from Ring/LL to Ring/Simple at 470 KiB, as we computed by hand. The forced
pairs change places at 87 KiB. Between the two sizes the tuner stays with LL
although Simple has already overtaken it, and 128 KiB lies in between.

How should we judge the tuner? It is a table, the table is a model, and for
a machine that stages every byte through host memory the model is poor: its
bandwidths are too high by factors of two to ten. And yet the largest miss
that our test can resolve is 15%, at a size between the true crossover and
the assumed one. The reason is that a decision needs less than a
prediction. The tuner only has to rank the pairs, and a wrong table ranks
them wrongly only between the true crossover and the assumed one. This is
what the fits taught us, seen from the other side. Near a crossover two
times are nearly equal, and no model ranks them reliably: the fits, which
describe each pair well, misplaced the crossover by a factor of seven. Far
from a crossover a ranking survives large errors. On the box there is a
second, less flattering reason: the pairs differ so little that few wrong
choices could do much harm. The tuner was wrong about every bandwidth in its
table and right about 24 of 26 decisions.

What follows for practice? Leave the choice to NCCL. `NCCL_ALGO` and
`NCCL_PROTO` are instruments for experiments like this one: a pair that is
forced for all sizes is the wrong pair for some of them, and on the box the
forced runs of small messages were slower for a reason that we could not
trace. A sweep like ours is worth its time in one situation, when a job
sends messages of one size over and over, as tensor parallelism does with
its activations, on a machine that is not of the kind the table was written
for. The sweep shows whether that size falls between an assumed crossover
and a true one. And before you blame NCCL for a slow collective, read its
log. The transport, the channels and the table say what NCCL believes about
the machine, and a wrong belief is easier to find there than in a timing.

<a id="subsec_lm_hw_hier_by_hand"></a>

## The Hierarchical All-Reduce by Hand

The hierarchical all-reduce in the form in which we derived it, with a ring
on every rail between the nodes, is not among the values of `NCCL_ALGO`.
(CollNet is, but it needs switches that add.) Our form can be written in a
dozen lines, because `torch.distributed` offers its three stages as
functions. We need two kinds of process group: one for the ranks of a node,
`intra_group`, and one for the ranks that share a rail, `inter_group`.
`reduce_scatter_tensor` leaves each rank with its slice of the node's sum,
`all_reduce` on the second group adds the slices across the nodes, and
`all_gather_into_tensor` puts the message together again. The two groups
need not use the same library. If the second one uses gloo, the library that
PyTorch uses for collectives on CPU tensors, the slice crosses through a
copy in pinned host memory.

```python
def hier_allreduce(tensor, intra_group, inter_group):  #@save
    """All-reduce tensor in place over every rank in three stages:
    reduce-scatter among the ranks of intra_group, all-reduce of each
    rank's shard across inter_group, all-gather in intra_group. The groups
    may use different backends: a CUDA tensor crosses a gloo group through
    a pinned host copy. tensor.numel() must be a multiple of the size of
    intra_group."""
    from torch import distributed as dist  # not in the d2l preamble
    flat = tensor.view(-1)
    shard = flat.new_empty(flat.numel() // dist.get_world_size(intra_group))
    dist.reduce_scatter_tensor(shard, flat, group=intra_group)
    if shard.is_cuda and dist.get_backend(inter_group) == 'gloo':
        host = torch.empty(shard.shape, dtype=shard.dtype, pin_memory=True)
        host.copy_(shard)
        dist.all_reduce(host, group=inter_group)
        shard.copy_(host)
    else:
        dist.all_reduce(shard, group=inter_group)
    dist.all_gather_into_tensor(flat, shard, group=intra_group)
    return tensor
```

The box has no second node, so we pretend. GPUs 0 and 1 form one "node" and
GPUs 2 and 3 another, each pair behind its own host bridge, with NCCL inside
the pairs. Between the pairs, from GPU 0 to GPU 2 and from GPU 1 to GPU 3,
the slices travel by gloo over the loopback interface, the network path of
the operating system that has no card behind it, one "rail" per GPU. These
are the gloo groups that [subsec_lm_hw_software_floor](networks.md#subsec_lm_hw_software_floor) timed, and
what was said there holds here: this emulates a slow network, and it is not
a data-center network. The table has five rows at two sizes. Two of them are
baselines: a flat all-reduce over gloo on all four ranks, in which every
link is slow, and a flat all-reduce over NCCL. The third is our three-stage
function. The last two, for orientation, are an all-reduce inside the pairs
and one between the pairs, each alone. The model columns are
[Eq.](#eq_lm_hw_ring_time) and [Eq.](#eq_lm_hw_hier_time), with the fits
of NCCL from [subsec_lm_hw_box_collectives](server-paths.md#subsec_lm_hw_box_collectives) and those of gloo from
[subsec_lm_hw_software_floor](networks.md#subsec_lm_hw_software_floor).

```python
hier = d2l.hier_vs_flat('box')  # 2 x 2: NCCL pairs, gloo across them
at = hier[hier['size'] == 2**28].set_index('variant')  # 256 MiB
gain = at.us['flat gloo'] / at.us['hierarchical']
predicted = at.model_us['flat gloo'] / at.model_us['hierarchical']
if not np.isnan(predicted):  # NaN without the two earlier sections' fits
    assert abs(gain / predicted - 1) < 0.2  # C4: the closed form predicts it
```

Three calls give the right sums. The last line of the output compares the
result with the sum of all ranks' inputs, computed on the CPU, and the two
agree up to rounding. And adding inside the pairs before crossing the slow
path helps about as much as the count says: at 256 MiB our function is 1.4
times faster than the flat all-reduce over gloo, where the formulas predict
1.6. It is slower than the flat all-reduce over NCCL. This is no surprise,
since that one never takes the slow path at all.

Two limits of the experiment should be stated. Our slow network is slow in
the wrong way. The output compares the two transports: NCCL's path through
host memory has 1.7 times the bandwidth of gloo and one thirty-fourth of
its latency, whereas a NIC differs from NVLink chiefly in bandwidth, by a
factor of twelve in our example. What we timed is therefore not the effect
of rails. And the model misses one row badly, the stage between the pairs,
which takes 122 ms where the formula says 66. The formula leaves out the
copies between the GPU and pinned host memory that our gloo stage makes.
Whether they account for the gap we have not measured.

<a id="subsec_lm_hw_coll_two_nodes"></a>

### Predictions for Two Nodes

Three things in this section are beyond the box. A tree deeper than a chain
needs several nodes. The effect of rails needs a NIC for every GPU.
Reduction in the network needs switches that reduce. The run that
[subsec_lm_hw_two_nodes](networks.md#subsec_lm_hw_two_nodes) waits for, on two nodes of eight A100 GPUs
each, with one NIC per GPU that reads and writes GPU memory directly (RDMA),
will also serve this section. It repeats the forced pairs on 16 ranks, and
it compares our `hier_allreduce` with NCCL's default, once with all NICs and
once with NCCL restricted to one NIC per node by the variable `NCCL_IB_HCA`.
The cell below is ready for the log, and until then it prints one status
line.

```python
d2l.show_pair_fits(d2l.fit_pairs(d2l.hw_campaign_log('cluster-nccl')))
```

We commit to three predictions now, so that the run can contradict us.

First, forced Ring and forced Tree change places within a factor of two of
the $S^*$ of [Eq.](#eq_lm_hw_ring_tree) with $G = 16$ and $d = 8$. The
formula wants the latency of one step and the rate of one link, and a fit
of a whole call delivers neither. For $\alpha$ we shall take the fitted
latency of forced Ring divided by its $2(G-1) = 30$ steps, and for $\beta$
the rate of one rail, which [subsec_lm_hw_two_nodes](networks.md#subsec_lm_hw_two_nodes) measures in the
same run. With the values of our example $S^*$ is 28 MB. If a hop inside a
node costs much less than a hop between nodes, it rises toward 56 MB
(exercise [Exercise](#ex_lm_hw_coll-crossover)). A crossover between 14 and 56
MB therefore confirms the count. No crossover at all, or one at a few
hundred kilobytes, would mean that the steps or the bytes are not what we
assumed. NCCL's log, which prints its trees, would then be the place to
look.

Second, with all eight NICs of a node in use, our three calls take about as
long as NCCL's default at large sizes. NCCL's channels already spread over
the NICs, and by our count a ring in eight copies is then as fast as the
hierarchical all-reduce. Little is left for us to gain.

Third, with one NIC per node the advantage of the hierarchical all-reduce
over a flat ring shrinks from the factor of about 7 of our example to less
than 2. If NCCL's default on one NIC is such a ring, our function beats it
by about that margin. If it does not, the log will show which algorithm the
default ran in the ring's place. A word of caution goes with this third
experiment. A node that is restricted to one NIC is also a common accident,
caused by a wrong value of `NCCL_IB_HCA` or by a NIC that is down, and it
looks like a slow network. Read the transport lines of the log before you
believe a slow result.

Until that run exists, the crossover of ring and tree and the effect of
rails remain counts. With the collective across nodes we have reached the
last operation that this chapter had to time, and like every operation
before it we measured it in seconds. Electricity and hardware are paid for
in other units. [sec_lm_energy_cost](energy-cost.md#sec_lm_energy_cost) converts the seconds into
joules and into money.

## Summary

The time of a collective is the number of its sequential steps times the
latency of a step, plus the bytes on its busiest link divided by the rate of
that link. A ring sends the fewest bytes, $2(G-1)S/G$ per rank, but needs
$2(G-1)$ steps. A double binary tree sends $2S$ in $2d$ steps, with $d$
about $\log_2 G$, and is the faster of the two below
$S^* = G\alpha\beta(G-1-d)$. In our example this is 28 to 44 MB for 16
ranks, and for a thousand ranks it exceeds nearly every message that a
training step sends. Between nodes a hierarchical all-reduce adds up inside
each node first and then all-reduces a slice of $S/g$ on each NIC. Against
a ring that has one NIC per node it is up to $(G-1)/(n-1)$ times faster.
Against a ring that runs in $g$ copies on all NICs it keeps only its
smaller count of bytes and steps. A switch that adds brings the bandwidth
term down to $S/\beta$. A
protocol sets the latency of a step and the share of the rate that carries
data, and a collective is a kernel whose channels occupy SMs. NCCL picks
algorithm and protocol from a table that models the machine. On the box the
bandwidths of the table are too high by factors of two to ten, and the
choice is nevertheless within noise of the best forced pair at 24 of 26
sizes; the largest miss is 15%, at 128 KiB. Far from a crossover a ranking
survives large errors, and near one it survives none. The crossover of ring
and tree and the effect of rails are predictions that a run on two nodes
will settle.

## Exercises

1. **Two trees.** A pipelined binary tree carries a message of $S$ bytes
   from the leaves to the root and back.
    1. How many bytes does a rank with two children send, and how many does
       it receive? Answer the same for a leaf, and for the root of NCCL's
       tree, which has a single child.
    1. Two trees carry $S/2$ each, and every leaf of one is an inner rank of
       the other. Show that no rank sends more than $2S$ bytes. In the two
       trees that `double_binary_tree(8)` returns, which ranks send less?
    1. No algorithm in which the GPUs do the adding themselves can send
       fewer than $2(G-1)S/G$ bytes per rank
       ([Patarasuk and Yuan 2009](../references.md#bib-Patarasuk-Yuan-2009)). How much could a third refinement of
       the tree still gain on 8 ranks, and on 1,024?
   <a id="ex_lm_hw_coll-two-trees"></a>

1. **The crossover on larger clusters.** Take nodes of eight GPUs with
   $\alpha = 10$ µs and $\beta = 25$ GB/s, as in the text.
    1. Compute $S^*$ of [Eq.](#eq_lm_hw_ring_tree) for 2, 4 and 16 nodes,
       with NCCL's $d = (g-1) + \lceil \log_2 n \rceil$.
    1. The gradient of a model with $N$ parameters has $4N$ bytes in fp32.
       On each of the three clusters, from which $N$ on is the ring the
       faster algorithm for an all-reduce of the whole gradient?
    1. The text used one $\alpha$ for all hops. Let a hop inside a node
       cost $\alpha_\textrm{in}$ and a hop between nodes
       $\alpha_\textrm{out} > \alpha_\textrm{in}$. Every step of a ring
       waits for its slowest hop. Rederive $S^*$. Does a small
       $\alpha_\textrm{in}$ favor the ring or the tree?
   <a id="ex_lm_hw_coll-crossover"></a>

1. **Reduction in the network.** Every GPU has one link of rate $\beta$ per
   direction to a network of switches.
    1. Argue that no all-reduce can take less than $S/\beta$, whatever the
       switches do.
    1. What bus bandwidth does a benchmark report for an all-reduce that
       reaches this bound on $G$ ranks, and what is its limit for large $G$?
    1. A cluster of 16 ranks with links of 25 GB/s reports a bus bandwidth
       of 47 GB/s for the all-reduce and of 24 GB/s for the all-gather.
       Which algorithm ran the all-reduce? Why can a switch that adds not
       help an all-gather?
   <a id="ex_lm_hw_coll-in-network"></a>

1. **Rails.** Consider the hierarchical all-reduce on $n$ nodes of $g$ GPUs
   with no latency and with links inside a node that are much faster than
   the NICs.
    1. Show that each NIC carries $2(n-1)S/(ng)$ bytes per direction, and
       derive the ratio $(G-1)/(n-1)$ to a ring through one NIC per node.
    1. Suppose that a node has a single NIC. Derive the ratio for this
       case and evaluate it for two nodes of eight. The cell of the text
       printed 1.6 for this configuration. What accounts for the
       difference?
    1. Now give every GPU its NIC back, and let the ring use all of them
       too, in $g$ copies of $S/g$ bytes that cross between the nodes on
       different NICs. Show that the ratio is the same as in the previous
       part, and find its limit for many nodes. What remains of the
       advantage of the hierarchical all-reduce on a large cluster?
    1. Now put the latency back. Count the sequential steps of the ring,
       of NCCL's tree and of the hierarchical all-reduce with a ring as its
       middle stage, on 2 nodes of 8 and on 16 nodes of 8. How would you
       change the middle stage for the larger cluster?
   <a id="ex_lm_hw_coll-rails"></a>

1. **A crossover from two fits.** Use the table of fits of the text: for
   Ring/LL, $\alpha = 33$ µs and $\beta = 2.31$ GB/s with the interval 2.21
   to 2.42; for Ring/Simple, $\alpha = 38$ µs and $\beta = 2.34$ GB/s.
    1. Reproduce the predicted crossover of about 600 KiB from the formula
       for $S_\times$, with $\phi = 1.5$.
    1. Evaluate the prediction with Ring/LL's $\beta$ at either end of its
       interval. What can the fits say about the crossover?
    1. Propose a way of locating the crossover that does not pass through
       $\alpha$ and $\beta$, and say which noise limits it. How would you
       arrange the runs so that slow drifts of the machine cancel?
   <a id="ex_lm_hw_coll-fits"></a>

1. [code] **Chunks.** Run `sim_collective` for the tree on 16 ranks at
   $S = 100\,S_b$, with 10, 100 and 1,000 chunks per half.
    1. How does the deviation from [Eq.](#eq_lm_hw_tree_time) depend on the
       number of chunks?
    1. A chunk can be forwarded only after it has arrived completely.
       Estimate the time this adds on a path of $d$ hops with $C$ chunks per
       half, and compare the estimate with your three runs.
    1. In a real library a chunk is not free: each needs its own flag or its
       own update of a counter. Which of NCCL's protocols has the smallest
       unit, and what does your estimate suggest about why that protocol
       suits small messages?
   <a id="ex_lm_hw_coll-chunks"></a>

1. [code] **Channels.** The variables `NCCL_MIN_CTAS` and `NCCL_MAX_CTAS`
   bound the number of channels. Each channel runs as one block of threads,
   which CUDA calls a CTA, and versions of NCCL before 2.17 called the two
   variables `NCCL_MIN_NCHANNELS` and `NCCL_MAX_NCHANNELS`. They are read
   when a process group is created.
    1. On a machine whose bandwidth is limited by the copies of NCCL's
       kernels, as on the box, should more channels speed up an all-reduce
       of 256 MiB? Should they speed up one of 4 KiB? Write down your
       predictions and your reasons.
    1. Time both all-reduces on all of your GPUs with the number of
       channels fixed at 1, 2, 4 and 8, and compare with your predictions.
    1. Run `d2l.nccl_info` and compute from its table the size at which the
       tuner changes from its pair for small messages to its pair for large
       ones. Does the choice that the log reports change there?
   <a id="ex_lm_hw_coll-channels"></a>

1. [code] **A collective beside a computation.** On two GPUs, let one
   process group run all-reduces of 64 MiB in a loop, started with
   `async_op=True`, while the same processes multiply two matrices of
   $4{,}096 \times 4{,}096$ numbers in bf16 in a second loop.
    1. Measure the rate of each loop alone and of both together. Which of
       the two slows down more?
    1. Repeat with the number of channels fixed at 1 and at 4 (see the
       previous exercise). What does a channel take from the matrix
       product?
    1. What does the result imply for a training step that hides its
       all-reduces behind the backward pass?
   <a id="ex_lm_hw_coll-overlap"></a>

1. **An all-reduce for a single NIC.** This exercise is open. A cluster has
   nodes of eight GPUs with fast links inside a node and one NIC per node.
    1. With `hier_allreduce` the eight slices of a node queue for the NIC.
       Design an all-reduce in which the node first reduces to as few bytes
       as possible, count its steps and the bytes through the NIC, and
       compare both with a flat ring and with `hier_allreduce` on one
       rail.
    1. Write your design with `torch.distributed` and check it against a
       sum on the CPU, as the text did. On a single machine you can test
       its correctness with gloo groups. What can such a test say about
       its speed, and what can it not say?
    1. This part needs such a cluster. Compare your design with NCCL's
       default there, and read in NCCL's log which algorithm the default
       ran.
   <a id="ex_lm_hw_coll-one-nic"></a>
