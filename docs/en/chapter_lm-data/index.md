<a id="chap_lm_data"></a>

# Data for Language Models

By now you can download a pretrained model and measure what it does
([chap_lm_pretrained](../chapter_lm-pretrained/index.md#chap_lm_pretrained)). The text it learned from was prepared by
someone else and, for many released models, never published; yet preparing
it is a large part of the work of training a language model. It starts from
billions of web pages, and every decision made before the first batch
changes what the model can ever learn: what to extract from a page, what to
throw away, what to read twice, and how to cut the rest into tokens.

For a long time such decisions were made by rules of thumb and seldom
published. The open corpora of the last few years publish the pipeline
together with the experiments behind it, so that others can check a choice
about data. This chapter builds one that a single machine can hold, from a
record of a web crawl to a token in a file on disk. It measures what each
step changes and writes every decision into a manifest, so that the corpus
can be rebuilt from hashes, audited, and corrected when a page has to be
removed.

The chapter moves in three steps. The first decides which documents exist:
it extracts text from pages ([sec_lm_crawl](crawl.md#sec_lm_crawl)), filters the text and
audits whose pages the filters remove ([sec_lm_quality_filtering](quality-filtering.md#sec_lm_quality_filtering)),
and takes out near-copies and leaked test items ([sec_lm_dedup](dedup.md#sec_lm_dedup)).
These steps are measured on the documents of a quarter of one Common Crawl
archive file, each set beside the text that FineWeb, a released corpus, kept
from the same record. The second step decides how often a model reads each
kind of text, and there the measure is a model: small proxy runs choose the
domain weights ([sec_lm_data_mixtures](data-mixtures.md#sec_lm_data_mixtures)) and test whether text
rewritten by a model can stretch a source that has run short
([sec_lm_synthetic_data](synthetic-data.md#sec_lm_synthetic_data)). The third cuts the text into tokens and
writes the files on which [chap_lm_pretraining](../chapter_lm-pretraining/index.md#chap_lm_pretraining) trains the book's
reference model ([sec_lm_tokenizers](tokenizers.md#sec_lm_tokenizers)). The second and third steps start from
FineWeb-Edu as released, which holds far more text.

Streaming the token files into training batches belongs to the next chapter,
and the data that teach a model to follow instructions and preferences
belong to [chap_lm_finetuning](../chapter_lm-finetuning/index.md#chap_lm_finetuning) and [chap_lm_rl](../chapter_lm-rl/index.md#chap_lm_rl). We assume
you know byte-level BPE ([sec_text-sequence](../chapter_recurrent-neural-networks/text-sequence.md#sec_text-sequence)), why bits per byte can
compare models with different tokenizers ([subsec_lm_bpb](../chapter_lm-pretrained/scoring.md#subsec_lm_bpb)), how a
paired comparison puts an error bar on a difference
([sec_lm_eval_suites](../chapter_lm-pretrained/eval-suites.md#sec_lm_eval_suites)), and what a text embedding is
([sec_lm_text_embeddings](../chapter_lm-encoders/text-embeddings.md#sec_lm_text_embeddings)).

The long computations, labelling pages with a model of 27 billion parameters
and training dozens of small language models, ran once on four 24 GB GPUs,
and their results ship with the book. Each notebook downloads them, checks
them against its configuration and repeats a small part; without a GPU it
skips what needs one and says so. Common Crawl grants no licence for the
pages it archives, so the book publishes only byte ranges and hashes, from
which the notebooks rebuild the documents. No notebook calls a paid service.

## Resources and Further Reading
The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read only
three, read the FineWeb blog post, the data chapters of the Smol Training
Playbook and the pipeline guide of the `tokenizers` library: between them
they cover how a filter is tested by training on its output, how a mixture
is planned, and how a tokenizer is assembled. The chapter has no notebook of
further reading.

**Courses**

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) has lectures on data sources, filtering, deduplication, mixing and tokenization, and an assignment that turns Common Crawl into filtered, deduplicated training data, the pipeline of [sec_lm_crawl](crawl.md#sec_lm_crawl), [sec_lm_quality_filtering](quality-filtering.md#sec_lm_quality_filtering) and [sec_lm_dedup](dedup.md#sec_lm_dedup).
- [Stanford CS224N](https://web.stanford.edu/class/cs224n/) and [CMU 11-711: Advanced Natural Language Processing](https://cmu-l3.github.io/anlp-spring2026) each give lectures to pretraining and its data, a shorter route through the questions of this chapter.
- Chapter 6 of the [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/en/chapter6/1) trains tokenizers with the `tokenizers` library. Read it before [sec_lm_tokenizers](tokenizers.md#sec_lm_tokenizers) if the library is new to you.

**Building a web corpus**

- The [FineWeb blog post](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1) describes how FineWeb chose its extractor, filters and deduplication by training small models on the output of each candidate, the method behind [sec_lm_crawl](crawl.md#sec_lm_crawl) to [sec_lm_dedup](dedup.md#sec_lm_dedup) and the proxy runs of [sec_lm_data_mixtures](data-mixtures.md#sec_lm_data_mixtures). Take the method; its numbers belong to its scale.
- Common Crawl's [getting-started page](https://commoncrawl.org/get-started) explains how its archives are organized and fetched, and the [trafilatura documentation](https://trafilatura.readthedocs.io/) lists the extraction options that [sec_lm_crawl](crawl.md#sec_lm_crawl) compares with FineWeb's settings.
- [Datatrove](https://github.com/huggingface/datatrove) is the library that built FineWeb: readers, extractors, the heuristic filters that [sec_lm_quality_filtering](quality-filtering.md#sec_lm_quality_filtering) checks its own rules against, and the MinHash stages of [sec_lm_dedup](dedup.md#sec_lm_dedup).
- The [FineWeb-Edu dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) gives the rubric, the classifier and the share of documents kept, the recipe that [sec_lm_quality_filtering](quality-filtering.md#sec_lm_quality_filtering) rebuilds with a newer labeller. [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) is its multilingual counterpart, whose slices [sec_lm_quality_filtering](quality-filtering.md#sec_lm_quality_filtering) and [sec_lm_tokenizers](tokenizers.md#sec_lm_tokenizers) use.
- [datasketch](https://github.com/ekzhu/datasketch) implements MinHash and banding and serves [sec_lm_dedup](dedup.md#sec_lm_dedup) as an independent check, and [deduplicate-text-datasets](https://github.com/google-research/deduplicate-text-datasets) is the suffix-array deduplicator whose method that section writes out on a small sample.
- The [dataset cards](https://huggingface.co/docs/hub/datasets-cards) of the Hugging Face Hub and [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) set the standard for documenting a corpus that the manifest and card of [sec_lm_crawl](crawl.md#sec_lm_crawl) follow.

**Mixtures and generated text**

- The [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) plans the data of a small model from start to finish, with chapters on mixtures, annealing and synthetic data that accompany [sec_lm_data_mixtures](data-mixtures.md#sec_lm_data_mixtures) and [sec_lm_synthetic_data](synthetic-data.md#sec_lm_synthetic_data).
- The reference implementations of [RegMix](https://github.com/sail-sg/regmix) and [DoReMi](https://github.com/sangmichaelxie/doremi) are the full-scale versions of the two methods that [sec_lm_data_mixtures](data-mixtures.md#sec_lm_data_mixtures) builds in miniature, and the [Dolma 3 pool card](https://huggingface.co/datasets/allenai/dolma3_pool) lists the sources behind the released mixture that the section reads as a case study.
- The cards of [Nemotron-CC-v2](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2) and [Cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) describe a rephrased crawl and a corpus generated from seeds, with their generators, prompts and licences, the two kinds of synthetic data of [sec_lm_synthetic_data](synthetic-data.md#sec_lm_synthetic_data).

**Tokenizers**

- The [pipeline guide](https://huggingface.co/docs/tokenizers/pipeline) of the `tokenizers` library explains the normalizer, pre-tokenizer, model and decoder from which [sec_lm_tokenizers](tokenizers.md#sec_lm_tokenizers) assembles the reference tokenizer.
- [SentencePiece](https://github.com/google/sentencepiece) trains the unigram and BPE models that [sec_lm_tokenizers](tokenizers.md#sec_lm_tokenizers) compares, and its documentation states the normalization defaults that the section turns off.
- [minbpe](https://github.com/karpathy/minbpe) writes byte-level BPE in a few hundred lines, a second implementation to read beside the tokenizer of [sec_text-sequence](../chapter_recurrent-neural-networks/text-sequence.md#sec_text-sequence).
