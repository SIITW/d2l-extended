<a id="chap_lm_inference"></a>

# Efficient Inference

The reader has a compressed model from [chap_lm_compression](../chapter_lm-compression/index.md#chap_lm_compression) and, from [sec_kv-cache](../chapter_transformers/kv-cache.md#sec_kv-cache) and [sec_hardware](../chapter_computational-performance/hardware.md#sec_hardware), a bound on how fast one GPU can decode it; the plain generation loop reaches a small fraction of that bound. This chapter takes one request, or a handful, from the eager loop to the bound and then past its per-token form: the kernels that read the weights and the cache at full bandwidth, the reduction orders that make outputs reproducible, the verification trick that checks several tokens per weight read, and the cache compressions that a trained model tolerates. It ends on a laptop, where the same bound holds with a tenth of the bandwidth.
