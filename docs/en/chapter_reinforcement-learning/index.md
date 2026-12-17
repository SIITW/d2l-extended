<a id="chap_reinforcement_learning"></a>

# Reinforcement Learning

Every model in this book so far was trained on a dataset that sat still: nothing the model predicted changed which example came next. Now consider a language model working through a mathematics problem. It writes a thousand tokens of reasoning, and only at the end does a checker say whether the answer is right. No token has a label of its own, and each one changes what the model can write next. A controller balancing a pole on a moving cart is in the same position: each push changes the angle it must correct next, and the only reward is the time the pole stays up. [Figure](#fig_rl_agent_env) draws this loop between the decision maker, the *agent*, and the world it acts on, the *environment*.

<a id="fig_rl_agent_env"></a>

![The loop between an agent and its environment. At step $t$ the agent, following its policy $\pi$, chooses an action $a_t$ (blue); the environment, governed by its transition probabilities $P$ and reward $r$, returns a reward $r_t$ and the next state $s_{t+1}$ (orange). Repeating the exchange produces the trajectory $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$.](../../../assets/en/img/mdl-rl-agent-env.svg)

**Figure.** The loop between an agent and its environment. At step $t$ the agent, following its policy $\pi$, chooses an action $a_t$ (blue); the environment, governed by its transition probabilities $P$ and reward $r$, returns a reward $r_t$ and the next state $s_{t+1}$ (orange). Repeating the exchange produces the trajectory $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$.

Two questions follow: which decisions deserve credit for a reward that arrives late, and how can a learner find good decisions when nobody shows it what they are? Richard Bellman answered the first in the 1950s when the rules are known: score each state by the reward still to come, turning a long horizon into a chain of one-step lookaheads ([Bellman 1957](../references.md#bib-BellmanDPBook)). In the 1980s Andrew Barto, Richard Sutton, and Chris Watkins learned those scores by trial and error ([Barto et al. 1983](../references.md#bib-Barto-Sutton-Anderson-1983); [Sutton 1988](../references.md#bib-Sutton-1988); [Watkins 1989](../references.md#bib-Watkins-1989)), and Ronald Williams showed how to improve the decision rule—the *policy*—directly from the rewards its attempts earn ([Williams 1992](../references.md#bib-Williams-1992)). Because the learner collects its own data, its mistakes change what it learns from next, which also explains why imitation alone falls short when a model never practices recovering from its own errors.

The chapter moves in three stages. First, we formalize Markov decision processes ([sec_mdp](mdp.md#sec_mdp)), compute exact optimal policies when the rules are known ([sec_valueiter](value-iter.md#sec_valueiter)), learn action values from sampled transitions ([sec_qlearning](qlearning.md#sec_qlearning)), and quantify exploration regret ([sec_exploration](exploration.md#sec_exploration)). Next, we study what expert demonstrations miss over long horizons ([sec_imitation](imitation.md#sec_imitation)) and what continuous dynamic programming becomes under known physics via the Linear-Quadratic Regulator (LQR), iterative LQR (iLQR), and receding-horizon Model Predictive Control (MPC) ([sec_optimal_control](optimal-control.md#sec_optimal_control)). Finally, we optimize policies directly via score-function gradients ([sec_policygradient](policy-gradient.md#sec_policygradient)), cut their variance with baselines and group-relative weights ([sec_baselines](baselines.md#sec_baselines)), and replace lookup tables with neural networks before mapping out the methods of this chapter and the next ([sec_deeprl](deep-rl.md#sec_deeprl)).

All examples run in PyTorch and JAX, and most are small enough to check every estimate against an exact solution. [chap_deep_rl](../chapter_deep-reinforcement-learning/index.md#chap_deep_rl) continues with bootstrapped critics, experience replay, learned dynamics models, and fixed offline datasets, while the Language Models part treats preference-based post-training in greater depth.

## Resources and Further Reading
The following freely available resources provide theoretical treatments, courses, implementations, and empirical guidance.

**Textbooks**

- Sutton and Barto, *Reinforcement Learning: An Introduction* ([Sutton and Barto 2018](../references.md#bib-Sutton-Barto-2018)) provides a comprehensive introduction to value methods, policy methods, planning, and function approximation. Sutton and Barto received the 2024 Turing Award for their foundational contributions to reinforcement learning.
- Szepesvári, *Algorithms for Reinforcement Learning* ([Szepesvári 2010](../references.md#bib-Szepesvari-2010)) states this chapter's algorithms and their guarantees in under a hundred pages.
- Bertsekas, *A Course in Reinforcement Learning* ([Bertsekas 2025](../references.md#bib-Bertsekas-2025)) develops reinforcement learning from the perspective of optimal control and dynamic programming.
- Agarwal, Jiang, Kakade, and Sun, *Reinforcement Learning: Theory and Algorithms* ([Agarwal et al. 2019](../references.md#bib-Agarwal-Jiang-Kakade-ea-2019)) supplies the sample-complexity rates this chapter states qualitatively.
- Lattimore and Szepesvári, *Bandit Algorithms* ([Lattimore and Szepesvári 2020](../references.md#bib-Lattimore-Szepesvari-2020)) is the full theory behind [sec_exploration](exploration.md#sec_exploration).
- For [sec_optimal_control](optimal-control.md#sec_optimal_control), [Kalman (1960)](../references.md#bib-Kalman-1960) and [Anderson and Moore (2007)](../references.md#bib-Anderson-Moore-2007) develop the Linear-Quadratic Regulator (LQR), Differential Dynamic Programming ([Mayne 1966](../references.md#bib-Mayne-1966)) and iterative LQR ([Li and Todorov 2004](../references.md#bib-Li-Todorov-2004)) extend backward Riccati passes to nonlinear trajectory optimization, [Rawlings et al. (2017)](../references.md#bib-Rawlings-Mayne-Diehl-2017) covers constrained receding-horizon Model Predictive Control, and [Tedrake (2023)](../references.md#bib-Tedrake-2023) treats underactuated robotics and trajectory optimization.

**Courses**

- [Berkeley CS285: Deep Reinforcement Learning](https://rail.eecs.berkeley.edu/deeprlcourse/) covers policy gradients, value methods, model-based learning, and offline reinforcement learning at the graduate level.
- [Stanford CS234: Reinforcement Learning](https://web.stanford.edu/class/cs234/) is the course closest in scope to this chapter: foundations, exploration, and policy gradients with their guarantees.
- [Stanford CS224R: Deep Reinforcement Learning](https://cs224r.stanford.edu/) covers the practice, imitation and offline methods included.
- [CMU 10-703: Deep Reinforcement Learning and Control](https://cmudeeprl.github.io/703website/) pairs the algorithms with control and physical embodiment.
- [MIT 6.7920: Reinforcement Learning: Foundations and Methods](https://web.mit.edu/6.7920/www/) develops the dynamic-programming theory introduced in [sec_valueiter](value-iter.md#sec_valueiter).

**Annotated implementations**

- [CleanRL](https://github.com/vwxyzjn/cleanrl) ([Huang et al. 2022](../references.md#bib-Huang-Dossa-Ye-ea-2022)) provides single-file, benchmarked implementations of the major deep reinforcement learning algorithms discussed after [sec_deeprl](deep-rl.md#sec_deeprl).
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) ([Raffin et al. 2021](../references.md#bib-Raffin-Hill-Gleave-ea-2021)) provides library implementations of the same algorithms, with tuned hyperparameters in its accompanying zoo.
- [Gymnasium](https://gymnasium.farama.org/) ([Towers et al. 2024](../references.md#bib-Towers-Kwiatkowski-Terry-ea-2024)) documents the environment interface used throughout these chapters.

**Empirical practice**

- [Spinning Up in Deep RL](https://spinningup.openai.com/) ([Achiam 2018](../references.md#bib-Achiam-2018)) is a short curriculum from the score function to SAC, written to be read beside running code.
- [The 37 Implementation Details of Proximal Policy Optimization](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) ([Huang et al. 2022](../references.md#bib-Huang-Dossa-Raffin-ea-2022)) documents how implementation choices omitted from algorithm descriptions affect PPO performance and reproducibility.
