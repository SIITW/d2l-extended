<a id="sec_diffusion-further-reading"></a>

# Further Reading

This section collects monographs, tutorials, reference implementations, and primary literature extending the methods developed in this chapter.

## Monographs, Courses and Code

- [*The Principles of Diffusion Models*](https://arxiv.org/abs/2510.21890) ([Lai et al. 2025](../references.md#bib-Lai-Song-Kim-ea-2025)) derives diffusion models along the variational, score-based, and flow-based routes and shows where they meet.
- The [notes, lectures, and labs](https://diffusion.csail.mit.edu/) of MIT's course 6.S184 ([Holderrieth and Erives 2025](../references.md#bib-Holderrieth-Erives-2025)) cover flow matching, latent diffusion transformers, and discrete diffusion.
- [*Diffusion Meets Flow Matching*](https://diffusionflow.github.io/) ([Gao et al. 2024](../references.md#bib-Gao-Hoogeboom-Heek-ea-2024)) illustrates with interactive figures that DDIM and the Euler flow-matching sampler are equivalent under a schedule rescaling.
- The [*Flow Matching Guide and Code*](https://arxiv.org/abs/2412.06264) ([Lipman et al. 2024](../references.md#bib-Lipman-Havasi-Holderrieth-ea-2024)) and its [library](https://github.com/facebookresearch/flow_matching) provide full proofs and reference code for [sec_diffusion-gaussian-paths](gaussian-paths.md#sec_diffusion-gaussian-paths).
- [*Step-by-Step Diffusion*](https://arxiv.org/abs/2406.08929) ([Nakkiran et al. 2025](../references.md#bib-Nakkiran-Bradley-Zhou-ea-2025)) derives deterministic and stochastic samplers ([sec_diffusion-integration](integration.md#sec_diffusion-integration) and [sec_diffusion-samplers](samplers.md#sec_diffusion-samplers)) from elementary probability without stochastic calculus.
- Sander Dieleman's [blog](https://sander.ai/) examines frequency-space denoising ([Dieleman 2024](../references.md#bib-Dieleman-2024)), latent representations ([Dieleman 2025](../references.md#bib-Dieleman-2025)), flow maps ([Dieleman 2026](../references.md#bib-Dieleman-2026)), and continuous versus discrete diffusion for language ([Dieleman 2026](../references.md#bib-Dieleman-2026b)).
- Reference implementations include the [official DDPM repository](https://github.com/hojonathanho/diffusion) ([Ho et al. 2020](../references.md#bib-ho2020denoising)), the [Score SDE repository](https://github.com/yang-song/score_sde_pytorch) ([Song et al. 2021](../references.md#bib-song2021score)), and the [MDLM repository](https://github.com/kuleshov-group/mdlm) ([Sahoo et al. 2024](../references.md#bib-Sahoo-Arriola-Schiff-ea-2024)).
- The [*Deep Generative Models* course](https://kuleshov-group.github.io/dgm-website/) ([Kuleshov 2023](../references.md#bib-Kuleshov-2023)), Yang Song's [score-based tutorial](https://yang-song.net/blog/2021/score/) ([Song 2021](../references.md#bib-Song-2021)), Lilian Weng's [*What Are Diffusion Models?*](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) ([Weng 2021](../references.md#bib-Weng-2021)), and [Luo (2022)](../references.md#bib-Luo-2022) provide accessible reviews of score matching and variational diffusion.

Five primary papers are particularly foundational: [Karras et al. (2022)](../references.md#bib-Karras-Aittala-Aila-ea-2022) (EDM) disentangle the sampler, preconditioning, and noise schedule; [Esser et al. (2024)](../references.md#bib-Esser-Kulal-Blattmann-ea-2024) (Stable Diffusion 3) combine rectified flow with multimodal diffusion transformers; [Lu et al. (2025)](../references.md#bib-Lu-Zhou-Bao-ea-2025) (DPM-Solver++) analyze high-order solvers under guidance; [Lu and Song (2025)](../references.md#bib-Lu-Song-2025) (sCM) stabilize continuous-time consistency models at scale; and [Sahoo et al. (2024)](../references.md#bib-Sahoo-Arriola-Schiff-ea-2024) (MDLM) give a clean formulation of masked discrete diffusion. Neighboring topics appear in [sec_gan-further-reading](../chapter_generative-adversarial-networks/further-reading.md#sec_gan-further-reading) (adversarial and distribution-matching distillation, FID evaluation) and [sec_mdl-dynamics-further-reading](../chapter_mdl-dynamics/further-reading.md#sec_mdl-dynamics-further-reading) (exponential integrators, score-error bounds, and Schrödinger bridges).

## Energy-Based Models and Score Matching

**Training energy-based models.** [Song and Kingma (2021)](../references.md#bib-Song-Kingma-2021) survey maximum-likelihood training for unnormalized densities. Contrastive divergence initializes short MCMC chains at the data ([Hinton 2002](../references.md#bib-Hinton-2002)), which prevents mixing across separated modes ([sec_diffusion-denoising](denoising.md#sec_diffusion-denoising)), whereas persistent contrastive divergence maintains chain states across parameter updates ([Tieleman 2008](../references.md#bib-Tieleman-2008); [Du and Mordatch 2019](../references.md#bib-Du-Mordatch-2019)).

**Noise-contrastive estimation.** Rather than eliminating the normalizer by differentiation, [Gutmann and Hyvärinen (2012)](../references.md#bib-Gutmann-Hyvarinen-2012) treat it as a learnable parameter and train the model via logistic regression against a known noise distribution.

**Limits of score matching.** The blindness of the Fisher divergence to mode weights across low-density valleys ([sec_diffusion-denoising](denoising.md#sec_diffusion-denoising)) is analyzed by [Wenliang and Kanagawa (2020)](../references.md#bib-Wenliang-Kanagawa-2020), and [Koehler et al. (2022)](../references.md#bib-Koehler-Heckett-Risteski-2022) bound the statistical efficiency of score matching via isoperimetric constants.

**Noise-ladder heuristics.** [Song and Ermon (2020)](../references.md#bib-Song-Ermon-2020) gave four practical rules for geometric noise ladders ([sec_diffusion-gaussian-paths](gaussian-paths.md#sec_diffusion-gaussian-paths)): setting the maximum noise scale to the maximum pairwise training distance, choosing adjacent levels close enough that high-probability shells overlap (Exercise [Exercise](gaussian-paths.md#ex_gaussian-paths-ladder-spacing) of [sec_diffusion-gaussian-paths](gaussian-paths.md#sec_diffusion-gaussian-paths)), tuning the Langevin step size, and applying an exponential moving average to the weights.

**Empirical Bayes.** Tweedie's formula originated in empirical Bayes estimation ([Robbins 1956](../references.md#bib-Robbins-1956)), and [Efron (2011)](../references.md#bib-Efron-2011) popularized its use for correcting selection bias in high-dimensional estimation.

## Image Networks and Guidance

**U-Net architectures at scale.** [Dhariwal and Nichol (2021)](../references.md#bib-Dhariwal-Nichol-2021) (ADM) augmented the DDPM U-Net with multi-resolution attention, residual resampling, and adaptive group normalization. [Karras et al. (2024)](../references.md#bib-Karras-Aittala-Lehtinen-ea-2024) (EDM2) redesigned the U-Net to preserve activation and weight magnitudes and introduced post-hoc EMA reconstruction from periodic checkpoints.

**Guidance without saturation.** Large guidance scales can saturate pixel intensities (Exercise [Exercise](image-diffusion.md#ex_image-diffusion-thresholding) of [sec_diffusion-images](image-diffusion.md#sec_diffusion-images)). [Sadat et al. (2025)](../references.md#bib-Sadat-Hilliges-Weber-2025) decompose the guidance update into components parallel and orthogonal to the conditional prediction, damping the parallel component to prevent saturation.

**Spatial conditioning.** ControlNet ([Zhang et al. 2023](../references.md#bib-Zhang-Rao-Agrawala-2023)) conditions a pretrained text-to-image model on spatial maps (edges, depth, pose) using a trainable copy of the encoder connected via zero-initialized layers.

## Evaluation, Memorization and Generalization

**Prompt alignment.** Because Fréchet distance measures distributional similarity rather than prompt adherence, CLIPScore ([Hessel et al. 2021](../references.md#bib-Hessel-Holtzman-Forbes-ea-2021)) measures image-caption similarity in a joint embedding, while GenEval ([Ghosh et al. 2023](../references.md#bib-Ghosh-Hajishirzi-Schmidt-2023)) verifies object counts, positions, and attributes with an object detector.

**Memorization.** [Carlini et al. (2023)](../references.md#bib-Carlini-Hayes-Nasr-ea-2023) extract near-duplicates of training images from large text-to-image models, and [Biroli et al. (2024)](../references.md#bib-Biroli-Bonnaire-deBortoli-ea-2024) identify distinct dynamical regimes in the reverse process corresponding to class commitment (speciation) and training-point memorization (collapse).

**Generalization of denoisers.** Although the exact empirical minimizer of the denoising objective memorizes a finite training set, [Bertrand et al. (2025)](../references.md#bib-Bertrand-Gagneux-Massias-ea-2025) show that target noise alone does not explain generalization. Denoisers trained on disjoint subsets learn nearly identical score fields ([Kadkhodaie et al. 2024](../references.md#bib-Kadkhodaie-Guth-Simoncelli-ea-2024)), largely governed by convolutional locality and equivariance ([Kamb and Ganguli 2025](../references.md#bib-Kamb-Ganguli-2025)); see [Massias and Bertrand (2026)](../references.md#bib-Massias-Bertrand-2026) for a survey.

## Samplers, Editing and Inverse Problems

**Solvers for guided sampling.** Large guidance scales destabilize high-order noise-prediction solvers (Exercise [Exercise](samplers.md#ex_samplers-dpm-solver) of [sec_diffusion-samplers](samplers.md#sec_diffusion-samplers)). DPM-Solver++ ([Lu et al. 2025](../references.md#bib-Lu-Zhou-Bao-ea-2025)) instead parameterizes multistep updates in terms of the clean-image estimate, and UniPC ([Zhao et al. 2023](../references.md#bib-Zhao-Bai-Rao-ea-2023)) adds a zero-overhead corrector step.

**Stochasticity in ODE solvers.** [Karras et al. (2022)](../references.md#bib-Karras-Aittala-Aila-ea-2022) inject a small amount of noise before each Heun step, while Restart sampling ([Xu et al. 2023](../references.md#bib-Xu-Deng-Cheng-ea-2023)) alternates deterministic ODE integration with larger forward-noise jumps to contract accumulated discretization error.

**Exact inversion.** Because DDIM inversion ([sec_diffusion-samplers](samplers.md#sec_diffusion-samplers)) accumulates discretization error under classifier-free guidance, null-text inversion ([Mokady et al. 2023](../references.md#bib-Mokady-Hertz-Aberman-ea-2023)) optimizes the unconditional embedding around an unguided trajectory, while EDICT ([Wallace et al. 2023](../references.md#bib-Wallace-Gokul-Naik-2023)) uses coupled affine transformations for exact invertibility.

**Inverse problems without retraining.** For linear inverse problems such as deblurring or super-resolution, Diffusion Posterior Sampling (DPS) ([Chung et al. 2023](../references.md#bib-Chung-Kim-Mccann-ea-2023)) approximates the measurement likelihood gradient at the posterior mean $\hat{\mathbf{x}}_0(\mathbf{x}_t)$, and DDRM ([Kawar et al. 2022](../references.md#bib-Kawar-Elad-Ermon-ea-2022)) operates in the spectral domain of the measurement operator.

## Schedules, Weighting and Likelihood

**Learned reverse variances.** Alongside the cosine schedule ([sec_diffusion-gaussian-paths](gaussian-paths.md#sec_diffusion-gaussian-paths)), [Nichol and Dhariwal (2021)](../references.md#bib-Nichol-Dhariwal-2021) parameterize the reverse variance as a learned interpolation between $\tilde\beta_k$ and $\beta_k$ trained on the variational bound.

**Min-SNR weighting.** [Hang et al. (2023)](../references.md#bib-Hang-Gu-Li-ea-2023) weight the clean-image squared error by $\min(\mathrm{SNR}_t, \gamma)$ (equivalently weighting the noise error by $\min(1, \gamma e^{-\lambda})$), preventing low-noise steps from dominating gradient updates.

**Likelihood optimization.** Variational diffusion models (VDM) ([Kingma et al. 2021](../references.md#bib-Kingma-Salimans-Poole-ea-2021)) optimize the noise schedule to minimize the variance of the ELBO estimator; [Song et al. (2021)](../references.md#bib-Song-Durkan-Murray-ea-2021) derive the likelihood-weighting schedule for continuous-time score matching; and [Zheng et al. (2023)](../references.md#bib-Zheng-Lu-Chen-ea-2023) improve exact likelihood training and evaluation for the probability-flow ODE.

## Latents, Text and Video

**Text conditioning.** Large text-to-image models condition on frozen CLIP ([Radford et al. 2021](../references.md#bib-radford2021learning)) or T5 ([Raffel et al. 2020](../references.md#bib-raffel2020exploring)) text encoders via cross-attention ([sec_diffusion-latent](latent-diffusion.md#sec_diffusion-latent)) or joint image-text self-attention ([Esser et al. 2024](../references.md#bib-Esser-Kulal-Blattmann-ea-2024)); [Saharia et al. (2022)](../references.md#bib-saharia2022photorealistic) showed that scaling the text encoder improves prompt alignment more than scaling the U-Net.

**Representation alignment and autoencoders.** REPA ([Yu et al. 2025](../references.md#bib-Yu-Kwak-Jang-ea-2025)) accelerates latent DiT training by aligning intermediate hidden states with a pretrained vision encoder. Deep Compression Autoencoders (DC-AE) ([Chen et al. 2025](../references.md#bib-Chen-Cai-Chen-ea-2025)) increase spatial downsampling beyond $8\times$, while representation autoencoders ([Zheng et al. 2026](../references.md#bib-Zheng-Ma-Tong-ea-2026)) pair a frozen semantic encoder (such as DINO) with a learned decoder.

**Video generation.** Video diffusion models apply 3D spatiotemporal autoencoders and factorized or joint attention over space and time ([Ho et al. 2022](../references.md#bib-Ho-Salimans-Gritsenko-ea-2022); [Blattmann et al. 2023](../references.md#bib-Blattmann-Dockhorn-Kulal-ea-2023); [Polyak et al. 2024](../references.md#bib-Polyak-Zohar-Brown-ea-2024)).

## Few-Step Generation

**Progressive and guidance distillation.** Progressive distillation ([Salimans and Ho 2022](../references.md#bib-Salimans-Ho-2022)) iteratively halves the step count of a teacher and introduced $\mathbf{v}$-prediction for numerical stability at low SNR. [Meng et al. (2023)](../references.md#bib-Meng-Rombach-Gao-ea-2023) distill classifier-free guidance into a single pass conditioned on the guidance scale $\gamma$.

**Consistency and flow maps at scale.** Improved consistency training (iCT) ([Song and Dhariwal 2024](../references.md#bib-Song-Dhariwal-2024)) removes the teacher in discrete time, while sCM ([Lu and Song 2025](../references.md#bib-Lu-Song-2025)) stabilizes continuous-time consistency training at ImageNet scale using trigonometric paths and tangent normalization. Improved MeanFlow ([Geng et al. 2026](../references.md#bib-Geng-Lu-Wu-ea-2026)) regresses directly onto instantaneous velocities, and [Boffi et al. (2025)](../references.md#bib-Boffi-Albergo-VandenEijnden-2025) analyze self-distillation across Eulerian, Lagrangian, and compositional flow-map identities.

## Discrete Diffusion

**Alternative kernels and remasking.** Discrete flow matching ([Gat et al. 2024](../references.md#bib-Gat-Remez-Shaul-ea-2024)) formulates discrete generation via probability paths on the simplex. Uniform corruption kernels allow tokens to be revised at any step, and [Sahoo et al. (2025)](../references.md#bib-Sahoo-Deschenaux-Gokaslan-ea-2025) connect uniform discrete diffusion to thresholded Gaussian diffusion. ReMDM ([Wang et al. 2025](../references.md#bib-Wang-Schiff-Sahoo-ea-2025)) introduces remasking into absorbing diffusion, and [Kim et al. (2025)](../references.md#bib-Kim-Shah-Kontonis-ea-2025) demonstrate the strong effect of confidence-ordered unmasking on reasoning tasks such as Sudoku.

**Diffusion language models.** LLaDA ([Nie et al. 2025](../references.md#bib-Nie-Zhu-You-ea-2025)) trains an 8B masked diffusion language model from scratch, while Dream ([Ye et al. 2025](../references.md#bib-Ye-Xie-Zheng-ea-2025)) initializes from an autoregressive checkpoint. Block diffusion ([Arriola et al. 2025](../references.md#bib-Arriola-Gokaslan-Chiu-ea-2025)) combines autoregressive generation across blocks with parallel diffusion within blocks, and Fast-dLLM ([Wu et al. 2026](../references.md#bib-Wu-Zhang-Xue-ea-2026)) adds KV-cache reuse ([sec_kv-cache](../chapter_transformers/kv-cache.md#sec_kv-cache)). [Zheng et al. (2025)](../references.md#bib-Zheng-Chen-Mao-ea-2025) caution that 32-bit Gumbel-max sampling artificially lowers the sampling temperature, which makes reported generative perplexity look better than it is, at the cost of sample entropy.

## Post-Training and Applications Beyond Vision and Text

**Reinforcement learning and preference optimization.** DDPO ([Black et al. 2024](../references.md#bib-Black-Janner-Du-ea-2024)) and Flow-GRPO ([Liu et al. 2025](../references.md#bib-Liu-Liu-Liang-ea-2025)) apply policy-gradient updates ([sec_rl_sequences](../chapter_deep-reinforcement-learning/rl-sequences.md#sec_rl_sequences)) to the stochastic reverse transitions of diffusion and flow models. Diffusion-DPO ([Wallace et al. 2024](../references.md#bib-Wallace-Dang-Rafailov-ea-2024)) adapts direct preference optimization by substituting the diffusion ELBO for the intractable model log-likelihood.

**Audio, robotics and proteins.** DiffWave ([Kong et al. 2021](../references.md#bib-Kong-Ping-Huang-ea-2021)) applies diffusion to raw audio waveforms. Diffusion policies ([Chi et al. 2023](../references.md#bib-Chi-Feng-Du-ea-2023)) model multimodal robot action trajectories conditioned on visual observations, avoiding the mode-averaging failure of direct MSE policy regression. Multimodal protein models ([Campbell et al. 2024](../references.md#bib-Campbell-Yim-Barzilay-ea-2024)) jointly diffuse continuous 3D atomic coordinates and discrete amino-acid sequences.

[Discussions](https://d2l.discourse.group/t/36894)
