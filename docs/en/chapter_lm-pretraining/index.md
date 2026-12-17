<a id="chap_lm_pretraining"></a>

# Pretraining

The last language model that we trained from nothing was the small GPT of
[sec_gpt](../chapter_transformers/gpt.md#sec_gpt). It read a single text file on one GPU, and its training
was over before anything had the time to go wrong. Since then we have
measured models that others trained ([chap_lm_pretrained](../chapter_lm-pretrained/index.md#chap_lm_pretrained)) and
prepared the text that such models learn from, down to the token files on
disk ([chap_lm_data](../chapter_lm-data/index.md#chap_lm_data)). The step from those files to a checkpoint we
have not yet taken. What is there in a pretraining run that so short a run
never shows, and how would we know that each part of it works?

The architecture will not tell us, for it is the transformer that we know.
What is new is the run. It lasts hours or days, so it is interrupted and
must go on with the batch at which it stopped. Nobody watches it, and
whether it went well is decided afterwards, from a log. It may compute in
eight bits where we used sixteen, and long after it has ended it may be
continued on new text or on longer inputs. For years this craft stayed
inside the few laboratories that could afford such runs. Several have since
published theirs whole, with configurations, logs and intermediate
checkpoints, so that it can now be taught from evidence.

We teach it on one run that a single machine can hold. The *reference
model* of this chapter is a decoder with 138 million parameters that reads
three billion tokens of the corpus of [chap_lm_data](../chapter_lm-data/index.md#chap_lm_data). We build this
run and then change one thing at a time. Every section meets the same
difficulty: almost nothing that goes wrong in such a run raises an error. A
faulty run still trains, and it still reports a loss. So we work out what a
quantity should read before we measure it, and we set every difference
between two runs against the difference between two runs that share
everything but their random seed. More than once an expected effect turns
out smaller than this yardstick, and then we say so.

The chapter has three movements. The first is the run itself.
[sec_lm_data_path](data-path.md#sec_lm_data_path) makes its input exact, so that the batch of any
step can be produced again after a restart.
[sec_lm_reference_model](reference-model.md#sec_lm_reference_model) then trains the reference model, reads its
log column by column, and raises the learning rate until training fails,
since a well-tuned run offers no failure to study. The second movement
changes the run. Can its arithmetic drop to eight or four bits
([sec_lm_low_precision](low-precision.md#sec_lm_low_precision))? What does a finished model lose of what
it knew when it is continued on a new kind of text, and what can be done
about it ([sec_lm_continued_pretraining](continued-pretraining.md#sec_lm_continued_pretraining))? Does a model that was
made to accept a window four times as long also use it
([sec_lm_long_context](long-context.md#sec_lm_long_context))? The third steps back to the two numbers
that all of this took for granted, the size of the model and the number of
its training tokens. How should they be chosen once the tokens that the
model will generate are counted as well ([sec_lm_budgets](budgets.md#sec_lm_budgets))?

The ingredients of the recipe are not taught again. We assume AdamW and the
schedule of its learning rate ([sec_adamw](../chapter_optimization/adam.md#sec_adamw),
[sec_scheduler](../chapter_optimization/lr-scheduler.md#sec_scheduler)), mixed precision
([sec_memory_precision](../chapter_computational-performance/memory-precision.md#sec_memory_precision)) and rotary positions
([subsec_pos-rope](../chapter_attention/positional-information.md#subsec_pos-rope)). We also assume the rule for dividing a
training budget between parameters and tokens ([sec_scaling-laws](../chapter_transformers/scaling-laws.md#sec_scaling-laws))
and paired error bars ([sec_lm_eval_suites](../chapter_lm-pretrained/eval-suites.md#sec_lm_eval_suites)). Each is restated in a
clause where it is used. Everything here happens on one machine:
[chap_lm_hardware](../chapter_lm-hardware/index.md#chap_lm_hardware) looks at what the machine contributes to the
cost of a token, and [chap_lm_parallelism](../chapter_lm-parallelism/index.md#chap_lm_parallelism) at runs that span many.
Fine-tuning waits for [chap_lm_finetuning](../chapter_lm-finetuning/index.md#chap_lm_finetuning), and rounding a finished
model for inference for [chap_lm_compression](../chapter_lm-compression/index.md#chap_lm_compression).

The machine has four GPUs of 24 GB. The longest job, the reference run,
held all four for an evening, and most of the others took minutes to hours
on one. Each was run once, and its logs, checkpoints and evaluations are
published with the book: nobody should need four GPUs to read a chapter,
timings must come from a GPU that does nothing else, and later sections
must start from the same weights. A notebook downloads the results,
refuses them if their configuration differs from the call on its page, and
repeats what is cheap.
Many of its checks are equalities that run on a CPU in seconds, and the
rest fits on one GPU with 24 GB.

## Resources and Further Reading
The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read only
three, take build-nanogpt for a run that grows from an empty file, the Smol
Training Playbook for a run of real size as its authors ran it, and How
to Scale Your Model for the arithmetic. The chapter has no notebook of
further reading.

**Courses**

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) builds a language model piece by piece and tests every piece. Its [first assignment](https://github.com/stanford-cs336/assignment1-basics) ends in a training loop with checkpoints, the ground that [sec_lm_data_path](data-path.md#sec_lm_data_path) and [sec_lm_reference_model](reference-model.md#sec_lm_reference_model) cover, and its [assignment on scaling](https://github.com/stanford-cs336/assignment3-scaling) has students request small runs from a training service and fit a scaling law to them, the exercise that [sec_lm_budgets](budgets.md#sec_lm_budgets) carries out on twelve runs of our own.
- [CMU 11-711: Advanced Natural Language Processing](https://cmu-l3.github.io/anlp-spring2026) gives a lecture to pretraining and one to scaling laws, a shorter route through the questions of [sec_lm_reference_model](reference-model.md#sec_lm_reference_model) and [sec_lm_budgets](budgets.md#sec_lm_budgets).

**Training runs in the open**

- Andrej Karpathy's [build-nanogpt](https://github.com/karpathy/build-nanogpt) starts from an empty file and arrives, one commit and one stretch of video at a time, at a reproduction of the 124M-parameter GPT-2, with gradient accumulation, several GPUs and evaluation during training. Watch it beside [sec_lm_reference_model](reference-model.md#sec_lm_reference_model). His [nanochat](https://github.com/karpathy/nanochat) carries the same style through a whole small pipeline, from the tokenizer to a model that one can talk to.
- [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) keeps the record of a public contest: who trains a small language model to a fixed validation loss in the shortest time. Its history shows which changes to a recipe shorten a run, the Muon optimizer of [sec_muon](../chapter_optimization/muon.md#sec_muon) among them, and it is the place to look before the last exercise of [sec_lm_reference_model](reference-model.md#sec_lm_reference_model).
- The [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) tells how the 3B-parameter SmolLM3 was trained, by the people who trained it, including the checks that they made before and during the run. It is a longer companion to [sec_lm_reference_model](reference-model.md#sec_lm_reference_model).
- The [SmolLM3 blog post](https://huggingface.co/blog/smollm3) gives the same recipe in short: three stages of pretraining, then two stages that lengthen the window and a stage of training on reasoning traces. The [intermediate checkpoints](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-checkpoints) of these stages are public. [sec_lm_continued_pretraining](continued-pretraining.md#sec_lm_continued_pretraining) reads six of them, one per stage, for what each stage gained and what it cost on general text. The two long-context stages are the full-scale counterpart of [sec_lm_long_context](long-context.md#sec_lm_long_context).
- [OLMo-core](https://github.com/allenai/OLMo-core) is the training code behind the OLMo models, whose reports are the source of the setting of Adam's epsilon and of the repeated n-gram filter in [sec_lm_reference_model](reference-model.md#sec_lm_reference_model). Read its data loading and its checkpointing next to the stream of [sec_lm_data_path](data-path.md#sec_lm_data_path).

**Systems and arithmetic**

- [TorchTitan](https://github.com/pytorch/torchtitan) is PyTorch's platform for pretraining at scale. Its data pipeline, with packing and a state that can be checkpointed, and its training loop are the production counterparts of [sec_lm_data_path](data-path.md#sec_lm_data_path) and [sec_lm_reference_model](reference-model.md#sec_lm_reference_model).
- The [FlexAttention post](https://pytorch.org/blog/flexattention/) introduces the interface through which [sec_lm_data_path](data-path.md#sec_lm_data_path) hands its document mask to the attention kernel. Document masks are among its examples, and so is the soft cap on attention scores that [sec_lm_reference_model](reference-model.md#sec_lm_reference_model) tries as a remedy.
- [Supercharging Training using float8 and FSDP2](https://pytorch.org/blog/training-using-float8-fsdp2/) measures fp8 training with [`torchao`](https://github.com/pytorch/ao), the library that [sec_lm_low_precision](low-precision.md#sec_lm_low_precision) uses for two of its runs, on models of 1.8 to 405 billion parameters, and reports a higher throughput at an unchanged loss. Our small model shows the opposite in speed. Read the post after the section and work out what differs, the baseline included.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) counts the operations and the bytes of a transformer in training and in inference and sets them against what an accelerator offers. Its chapters on transformers and on inference go with the FLOP count of [sec_lm_reference_model](reference-model.md#sec_lm_reference_model) and the decode roofline of [sec_lm_budgets](budgets.md#sec_lm_budgets).
- The slides of the tutorial [Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/) treat prefill and decode, rooflines and the eight-bit and four-bit number formats from the side of inference, the second of the two costs that [sec_lm_budgets](budgets.md#sec_lm_budgets) adds up.
