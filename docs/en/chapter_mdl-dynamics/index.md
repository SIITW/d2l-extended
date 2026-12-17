<a id="chap_mdl-dynamics"></a>

# Dynamics: Differential Equations and Generative Flows

A residual network adds a small update to its input at every layer, gradient descent nudges weights downhill step by step, and a diffusion model turns noise into an image along a learned vector field. All three discretize differential equations—rules specifying how fast a state changes. Two practical questions follow immediately: how few steps can a sampler take, and how can we learn the velocity or score direction from example images alone?

Adding noise gradually to training images answers the second question from the reverse end. Although each noisy particle wanders unpredictably, the density of the whole cloud evolves deterministically, and reversing that evolution turns Gaussian noise back into data. Earlier chapters stop short of this machinery: backpropagation differentiates a fixed computation graph rather than an ODE solution, static probability does not track moving densities, and Brownian increments of order $\sqrt{\Delta t}$ break the ordinary chain rule.

The chapter unfolds in three stages. First, deterministic ODEs move single states exactly and numerically: the fastest decaying mode caps the step size of gradient descent and every explicit Runge–Kutta solver ([sec_mdl-euler-runge-kutta](mdl-numerical-solvers.md#sec_mdl-euler-runge-kutta)), while straighter transport paths enable few-step generation ([sec_mdl-rectified-flow](mdl-flow-matching-transport.md#sec_mdl-rectified-flow)). Along the way, driven linear ODEs yield the recurrence of state space models ([subsec_mdl-ode-driven-linear](mdl-odes-solvers.md#subsec_mdl-ode-driven-linear), [sec_ssm](../chapter_recurrent-modern/ssm.md#sec_ssm)), and deep residual networks ([sec_resnet](../chapter_convolutional-modern/resnet.md#sec_resnet)) pass to neural ODEs and continuous normalizing flows ([sec_mdl-neural-odes-cnf](mdl-neural-odes.md#sec_mdl-neural-odes-cnf)). Second, stochastic calculus repairs the chain rule ([sec_mdl-sdes](mdl-sdes.md#sec_mdl-sdes)) and tracks cloud densities through the Fokker–Planck equation, showing that time reversal requires only the *score* $\nabla \log p_t$ ([sec_mdl-fokker-planck-probability-flow](mdl-fokker-planck-probability-flow.md#sec_mdl-fokker-planck-probability-flow)). Third, least-squares regression on noisy or interpolated pairs learns the score or marginal velocity directly without ground-truth field labels ([sec_mdl-score-matching-diffusion-flow](mdl-score-matching-diffusion-flow.md#sec_mdl-score-matching-diffusion-flow), [sec_mdl-flow-matching-transport](mdl-flow-matching-transport.md#sec_mdl-flow-matching-transport)).

Readers headed straight for [chap_diffusion](../chapter_diffusion-models/index.md#chap_diffusion) may skip the continuous adjoint method ([sec_mdl-adjoint-method](mdl-neural-odes.md#sec_mdl-adjoint-method)) and optimal transport ([sec_mdl-ot-connection](mdl-flow-matching-transport.md#sec_mdl-ot-connection)) on a first pass. Most experiments here test samplers on closed-form vector fields so discretization errors can be isolated cleanly. We assume eigendecompositions ([sec_mdl-eigendecompositions](../chapter_mdl-linear-algebra/mdl-eigendecomposition.md#sec_mdl-eigendecompositions)), Jacobians ([subsec_mdl-jacobian](../chapter_mdl-calculus/mdl-matrix-calculus.md#subsec_mdl-jacobian)), and Gaussian conditioning, without measure theory.

## Notation
[Table](#tab_mdl-dyn-notation) lists the symbols that recur from one section
to the next. Each section restates the ones it needs and defines the letters
it uses only once. Where a letter in the table carries two meanings, its row
says where each one holds.

<a id="tab_mdl-dyn-notation"></a>

**Table.** Notation for the dynamics chapter.

| Symbol | Meaning | First used in |
|----------|----------------|------|
| $\mathbf x(t)\in\mathbb R^d$, $\dot{\mathbf x}$ | state, its time derivative | [sec_mdl-odes-solvers](mdl-odes-solvers.md#sec_mdl-odes-solvers) |
| $\mathbf x_0$ | state at $t=0$: the start of a trajectory; for a noising process, a data point | [sec_mdl-odes-solvers](mdl-odes-solvers.md#sec_mdl-odes-solvers) |
| $\mathbf f(\mathbf x,t)$ | vector field of an ODE; drift of an SDE | [sec_mdl-odes-solvers](mdl-odes-solvers.md#sec_mdl-odes-solvers); [sec_mdl-sdes](mdl-sdes.md#sec_mdl-sdes) |
| $\Phi_t$; $\Phi_{s\to t}$ | flow map, $\Phi_t(\mathbf x_0)=\mathbf x(t)$; the map from the state at time $s$ to the state at time $t$ | [sec_mdl-odes-solvers](mdl-odes-solvers.md#sec_mdl-odes-solvers) |
| $L$ | Lipschitz constant of $\mathbf f$ | [sec_mdl-odes-solvers](mdl-odes-solvers.md#sec_mdl-odes-solvers) |
| $T$ | final time (horizon) | [sec_mdl-odes-solvers](mdl-odes-solvers.md#sec_mdl-odes-solvers) |
| $\mathbf A$; $\lambda_j=a_j+\mathrm i\,b_j$; $\mathbf V$, $\boldsymbol\Lambda$ | matrix of a linear field $\dot{\mathbf x}=\mathbf A\mathbf x$; its eigenvalues; matrix of eigenvectors, diagonal matrix of eigenvalues | [sec_mdl-odes-solvers](mdl-odes-solvers.md#sec_mdl-odes-solvers) |
| $\lambda$ | an eigenvalue of $\mathbf A$ or of a Jacobian; for the reverse-time samplers, the multiple $\lambda g$ of the noise amplitude that they inject | [sec_mdl-odes-solvers](mdl-odes-solvers.md#sec_mdl-odes-solvers); [sec_mdl-fokker-planck-probability-flow](mdl-fokker-planck-probability-flow.md#sec_mdl-fokker-planck-probability-flow) |
| $\mathbf K$ | matrix $\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ of the rotation $\dot{\mathbf x}=\mathbf K\mathbf x$ | [sec_mdl-odes-solvers](mdl-odes-solvers.md#sec_mdl-odes-solvers) |
| $\mathbf J$ | Jacobian of $\mathbf f$ | [sec_mdl-odes-solvers](mdl-odes-solvers.md#sec_mdl-odes-solvers) |
| $\mathbf x^\star$ | fixed point of a field, $\mathbf f(\mathbf x^\star)=\mathbf 0$; for a gradient flow, a critical point of the loss | [sec_mdl-odes-solvers](mdl-odes-solvers.md#sec_mdl-odes-solvers) |
| $\mathbf u(t)$, $\mathbf B$ | an input and its matrix, in $\dot{\mathbf x}=\mathbf A\mathbf x+\mathbf B\mathbf u(t)$ | [sec_mdl-odes-solvers](mdl-odes-solvers.md#sec_mdl-odes-solvers) |
| $h$, $t_n=nh$, $\mathbf x_n$ | step size (written $\Delta t$ in [sec_mdl-sdes](mdl-sdes.md#sec_mdl-sdes) and [sec_mdl-fokker-planck-probability-flow](mdl-fokker-planck-probability-flow.md#sec_mdl-fokker-planck-probability-flow)), time grid, state at $t_n$ (exact, or a solver's iterate) | [sec_mdl-odes-solvers](mdl-odes-solvers.md#sec_mdl-odes-solvers); [sec_mdl-euler-runge-kutta](mdl-numerical-solvers.md#sec_mdl-euler-runge-kutta) |
| $\bar{\mathbf A}$, $\bar{\mathbf B}$ | exact step with the input held over $h$, $\mathbf x_{n+1}=\bar{\mathbf A}\mathbf x_n+\bar{\mathbf B}\mathbf u_n$ | [sec_mdl-odes-solvers](mdl-odes-solvers.md#sec_mdl-odes-solvers) |
| $R(z)$, $z=h\lambda$ | stability function of a solver | [sec_mdl-euler-runge-kutta](mdl-numerical-solvers.md#sec_mdl-euler-runge-kutta) |
| $\varepsilon_n$ | global error $\lVert\mathbf x_n-\mathbf x(t_n)\rVert$ | [sec_mdl-euler-runge-kutta](mdl-numerical-solvers.md#sec_mdl-euler-runge-kutta) |
| $\mathcal L$, $\eta$, $\mathbf H$ | loss, learning rate, Hessian | [sec_mdl-odes-solvers](mdl-odes-solvers.md#sec_mdl-odes-solvers); [sec_mdl-euler-runge-kutta](mdl-numerical-solvers.md#sec_mdl-euler-runge-kutta) |
| $N$ | number of steps to the final time: solver steps $n=1,\ldots,N$ with $Nh=T$ (the first two sections write $n$ for this number as well); in [sec_mdl-score-matching-diffusion-flow](mdl-score-matching-diffusion-flow.md#sec_mdl-score-matching-diffusion-flow) also the noise levels $t=1,\ldots,N$ of DDPM | [sec_mdl-neural-odes-cnf](mdl-neural-odes.md#sec_mdl-neural-odes-cnf) |
| $\boldsymbol\theta$ | network parameters | [sec_mdl-neural-odes-cnf](mdl-neural-odes.md#sec_mdl-neural-odes-cnf) |
| $\mathbf a(t)$ | adjoint state | [sec_mdl-neural-odes-cnf](mdl-neural-odes.md#sec_mdl-neural-odes-cnf) |
| $p_t$ | density of the state at time $t$ | [sec_mdl-neural-odes-cnf](mdl-neural-odes.md#sec_mdl-neural-odes-cnf) |
| $\boldsymbol\epsilon$ | in [sec_mdl-neural-odes-cnf](mdl-neural-odes.md#sec_mdl-neural-odes-cnf), the random probe of the trace estimator; from [sec_mdl-sdes](mdl-sdes.md#sec_mdl-sdes) on, standard Gaussian noise, as in $\mathbf x_t=\alpha_t\mathbf x_0+\sigma_t\boldsymbol\epsilon$, which [sec_mdl-flow-matching-transport](mdl-flow-matching-transport.md#sec_mdl-flow-matching-transport) also writes $\mathbf x_1$, the noise endpoint | [sec_mdl-neural-odes-cnf](mdl-neural-odes.md#sec_mdl-neural-odes-cnf); [sec_mdl-sdes](mdl-sdes.md#sec_mdl-sdes) |
| $\mathbf X_t$ ($X_t$ in one dimension) | state of a stochastic process at time $t$, a random variable; $\mathbf x$ is a value it takes | [sec_mdl-sdes](mdl-sdes.md#sec_mdl-sdes) |
| $\mathbf W_t$ | Brownian motion | [sec_mdl-sdes](mdl-sdes.md#sec_mdl-sdes) |
| $g$, $g(t)$; $\mathbf G$ | noise amplitude of an SDE (its diffusion coefficient), constant or varying in time; noise matrix | [sec_mdl-sdes](mdl-sdes.md#sec_mdl-sdes) |
| $\theta$ | rate of the OU process $dX=-\theta X\,dt+g\,dW$; in the scalar example of [sec_mdl-neural-odes-cnf](mdl-neural-odes.md#sec_mdl-neural-odes-cnf), the parameter of $\dot x=\theta x$ | [sec_mdl-neural-odes-cnf](mdl-neural-odes.md#sec_mdl-neural-odes-cnf); [sec_mdl-sdes](mdl-sdes.md#sec_mdl-sdes) |
| $\alpha_t$, $\sigma_t$ | mean factor and standard deviation of $\mathbf X_t$ given $\mathbf X_0$; $\sigma_t$ is the noise level | [sec_mdl-sdes](mdl-sdes.md#sec_mdl-sdes) |
| $\phi$ | a smooth function of the state: the function in Itô's lemma and the test function behind the Fokker--Planck equation (elsewhere an angle) | [sec_mdl-sdes](mdl-sdes.md#sec_mdl-sdes) |
| $\psi$ | a smooth scalar field, in the vector-calculus preliminaries | [sec_mdl-fokker-planck-probability-flow](mdl-fokker-planck-probability-flow.md#sec_mdl-fokker-planck-probability-flow) |
| $\mathbf s_t=\nabla\log p_t$; $\mathbf s_{\boldsymbol\theta}$ | score; learned score | [sec_mdl-fokker-planck-probability-flow](mdl-fokker-planck-probability-flow.md#sec_mdl-fokker-planck-probability-flow); [sec_mdl-score-matching-diffusion-flow](mdl-score-matching-diffusion-flow.md#sec_mdl-score-matching-diffusion-flow) |
| $\mathbf u_t$; $\mathbf u_{\boldsymbol\theta}$ | velocity that transports $p_t$ (the probability-flow velocity), unrelated to the input $\mathbf u(t)$; learned velocity | [sec_mdl-fokker-planck-probability-flow](mdl-fokker-planck-probability-flow.md#sec_mdl-fokker-planck-probability-flow); [sec_mdl-flow-matching-transport](mdl-flow-matching-transport.md#sec_mdl-flow-matching-transport) |
| $\mathbf j$ | probability current | [sec_mdl-fokker-planck-probability-flow](mdl-fokker-planck-probability-flow.md#sec_mdl-fokker-planck-probability-flow) |
| $\bar t=T-t$ | reversed clock | [sec_mdl-fokker-planck-probability-flow](mdl-fokker-planck-probability-flow.md#sec_mdl-fokker-planck-probability-flow) |
| $w_k$, $r_k(\mathbf x)$, $v_k$ | mixture weights, responsibilities, component variances | [sec_mdl-fokker-planck-probability-flow](mdl-fokker-planck-probability-flow.md#sec_mdl-fokker-planck-probability-flow) |
| $\beta(t)$; $\beta_t$, $\bar\alpha_t$ | rate of the variance-preserving SDE; noise schedule of DDPM, about $\beta(t)$ times the step (written $\beta_k$ in [sec_mdl-sdes](mdl-sdes.md#sec_mdl-sdes)), and its running product $\bar\alpha_t=\prod_{s\le t}(1-\beta_s)$, which is our $\alpha_t^2$ | [sec_mdl-sdes](mdl-sdes.md#sec_mdl-sdes); [sec_mdl-score-matching-diffusion-flow](mdl-score-matching-diffusion-flow.md#sec_mdl-score-matching-diffusion-flow) |
| $\bar{\mathbf x}_t$, $\bar\sigma_t$ | DDIM coordinates: the rescaled point $\mathbf x_t/\sqrt{\bar\alpha_t}$ and its ratio of noise to signal $\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}$ | [sec_mdl-score-matching-diffusion-flow](mdl-score-matching-diffusion-flow.md#sec_mdl-score-matching-diffusion-flow) |
| $w(t)$; $\gamma$ | weight of noise level $t$ in the loss; guidance scale | [sec_mdl-score-matching-diffusion-flow](mdl-score-matching-diffusion-flow.md#sec_mdl-score-matching-diffusion-flow) |
| $\pi$ | coupling: a joint law of pairs of data and noise, also called a pairing | [sec_mdl-flow-matching-transport](mdl-flow-matching-transport.md#sec_mdl-flow-matching-transport) |
| $\mathrm i$, $\mathbf I$ | imaginary unit (upright), identity matrix | throughout |
