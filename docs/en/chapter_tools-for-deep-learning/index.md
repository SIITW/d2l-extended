# Tools for Deep Learning

A notebook that runs on a laptop may fail as soon as the model, batch, or
context grows. The next decision is not automatically to buy the accelerator
with the highest advertised throughput. First determine whether the workload
fits in memory, whether computation or data movement is limiting it, and what a
completed experiment will cost. Training and serving then impose different
constraints: distributed training incurs accelerator-communication costs, whereas
serving must also meet latency and throughput targets while storing persistent
model and cache state.

This part develops these decisions from a single notebook to a deployed system.
Use the following table to find the section relevant to your problem.

| Task | Section | Principal question |
| :-- | :-- | :-- |
| Run and inspect the book locally | [sec_interactive_development](../chapter_appendix-tools-for-deep-learning/interactive-development.md#sec_interactive_development) | How should code, state, and outputs be organized for reproducible iteration? |
| Start without a local installation | [sec_hosted_notebooks](../chapter_appendix-tools-for-deep-learning/hosted-notebooks.md#sec_hosted_notebooks) | Which hosted environment provides the required framework and accelerator? |
| Rent compute | [sec_cloud_instances](../chapter_appendix-tools-for-deep-learning/cloud-instances.md#sec_cloud_instances) | What is the total cost per completed run, including setup and data transfer? |
| Choose hardware | [sec_hardware_buyers](../chapter_appendix-tools-for-deep-learning/hardware.md#sec_hardware_buyers) | Does the workload fit, and will compute, memory bandwidth, or interconnect limit it? |
| Find models, datasets, and evidence | [sec_software_ecosystem](../chapter_appendix-tools-for-deep-learning/software-ecosystem.md#sec_software_ecosystem) | Which artifact, implementation, or benchmark can be reproduced and trusted? |
| Scale training | [sec_training_systems](../chapter_appendix-tools-for-deep-learning/training-systems.md#sec_training_systems) | How should parameters, activations, data, and communication be partitioned? |
| Serve a model | [sec_model_serving](../chapter_appendix-tools-for-deep-learning/model-serving.md#sec_model_serving) | How do batching, latency, throughput, and cache memory interact? |
| Contribute to the book | [sec_developers_guide](../chapter_appendix-tools-for-deep-learning/developers-guide.md#sec_developers_guide) | How are changes tested and kept consistent across four frameworks? |
| Look up book utilities | [sec_utils](../chapter_appendix-tools-for-deep-learning/utils.md#sec_utils) and [sec_d2l](../chapter_appendix-tools-for-deep-learning/d2l.md#sec_d2l) | Where is a class or function defined and documented? |

Readers building a system can follow the table from top to bottom. Readers with
a specific operational question can consult the corresponding section
directly. Hardware names, prices, cloud interfaces, and library versions change
quickly, so the linked sections date such facts and emphasize measurements that
remain useful when the products change. The utility and `d2l` API pages are
searchable references rather than part of the teaching sequence.
