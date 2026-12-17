<a id="chap_optimization"></a>

# Optimization Algorithms

Every deep network in the preceding chapters was trained with a standard recipe—such as minibatch SGD with momentum $0.9$, or AdamW with linear warmup and cosine decay ([sec_training_recipes](../chapter_convolutional-modern/training-recipes.md#sec_training_recipes)). When a training run diverges to `nan`, we lower the learning rate; when progress stalls, we adjust the schedule or batch size. This chapter opens the black box of the optimizer to answer three practical questions: what determines the largest safe learning rate and the speed of convergence below it, how does each component of a modern training recipe reshape the update step, and how must those hyperparameters scale as models and batch sizes grow?

Gradient descent itself predates modern computing: Augustin-Louis Cauchy proposed it in 1847 to compute planetary orbits, and in 1951 Herbert Robbins and Sutton Monro analyzed root-finding under noisy observations with decaying step sizes. Across both classical and modern settings, two fundamental obstacles limit any gradient-based optimizer:

1. **Ill-conditioning (uneven curvature):** When the loss surface curves sharply in some directions and gently in others, a learning rate small enough to remain stable along the steepest direction makes painfully slow progress along the flattest directions.
2. **Gradient noise:** Because gradients are estimated from finite minibatches rather than the full dataset, every update carries sampling variance that prevents constant-step-size iterates from settling at a minimum.

<a id="fig_opt_two_obstacles"></a>

![The two obstacles on a valley whose curvature is $20$ times larger across than along ($\kappa = 20$). Left: gradient descent zig-zags across the steep direction and creeps along the flat one. Right: with noisy gradients and a constant step size, the iterates reach the minimum but never settle; they wander inside a noise ball (dashed ellipse: two standard deviations).](../../../assets/en/img/mdl-opt-two-obstacles.svg)

**Figure.** The two obstacles on a valley whose curvature is $20$ times larger across than along ($\kappa = 20$). Left: gradient descent zig-zags across the steep direction and creeps along the flat one. Right: with noisy gradients and a constant step size, the iterates reach the minimum but never settle; they wander inside a noise ball (dashed ellipse: two standard deviations).

[Figure](#fig_opt_two_obstacles) shows both obstacles on the same two-dimensional valley. Every design choice in a modern optimizer targets one of them through three levers:

* **Step direction:** Momentum ([sec_momentum](momentum.md#sec_momentum)), adaptive coordinate-wise methods such as Adam and AdamW ([sec_adam](adam.md#sec_adam)), and matrix-level orthogonalized methods such as Muon ([sec_muon](muon.md#sec_muon)) replace the raw gradient with a preconditioned or smoothed direction that travels faster along ill-conditioned valleys.
* **Step-size schedule:** Learning-rate warmup, cosine or linear decay, and warmup–stable–decay (WSD) schedules ([sec_scheduler](lr-scheduler.md#sec_scheduler)) navigate the trade-off between rapid early traversal and low final noise.
* **Minibatch size and scaling:** The critical batch size ([sec_batch_size](batch-size.md#sec_batch_size)) determines when larger minibatches stop reducing the number of optimization steps, while Maximal Update Parametrization ($\mu\text{P}$, [sec_scaling](scaling.md#sec_scaling)) allows learning rates tuned on a small proxy model to transfer directly to much wider networks.

We develop each method by pairing an analytical model (a two-dimensional quadratic valley with condition number $\kappa = 20$) with systematic empirical measurements on two neural network benchmarks introduced in [sec_test_models](test-models.md#sec_test_models): the convolutional classifier `FashionCNN` and the byte-level Transformer language model `TinyLM`. Finally, [sec_practice](practice.md#sec_practice) combines gradient clipping, weight averaging, and hyperparameter scaling into an end-to-end protocol for configuring and diagnosing large-scale training runs.

This chapter assumes familiarity with gradients, eigenvalues of symmetric matrices, and basic minibatch SGD ([subsec_linear-regression-minibatch-sgd](../chapter_linear-regression/linear-regression.md#subsec_linear-regression-minibatch-sgd)). We give concise derivations where they directly guide hyperparameter choices and defer longer mathematical proofs to [chap_mdl-optimization](../chapter_mdl-optimization/index.md#chap_mdl-optimization). Annotated references to textbooks, papers, and practitioner playbooks are collected in [sec_optimization-further-reading](further-reading.md#sec_optimization-further-reading).
