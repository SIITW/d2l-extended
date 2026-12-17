<a id="chap_lm_parallelism"></a>

# Parallelism Beyond One Node

The reader ran DDP on four GPUs in [sec_multi_gpu_concise](../chapter_computational-performance/multi-gpu-practice.md#sec_multi_gpu_concise) and FSDP once, on two GPUs, in [sec_sharding](../chapter_computational-performance/sharding.md#sec_sharding); an 8B model's 128 GB of training state fits no card, so the state is cut up and the pieces must talk, across machines, for weeks, while the hardware fails under them.
