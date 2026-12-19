# 数学公式速查

本页把全书反复用到的数学公式按主题集中列出，便于做题、读论文或听课时随手查阅。每条公式后标注主要出现的章节，
推导与记号约定以对应章节正文为准。

> 配套页面：[按研究方向划分的学习路线](learning-paths.md) · [知识图谱与先修关系](knowledge-graph.md) · [经典论文与章节对应表](classic-papers.md)
> 本页是编者整理的速查表，不是形式化公式手册；若与正文推导有出入，以正文与原始文献为准。

## 1. 线性代数（第 17 章）

**内积与范数**（第 17.1–17.2 节）

$$\langle x, y\rangle = x^\top y, \qquad \|x\|_2 = \sqrt{x^\top x}, \qquad \|x\|_1 = \sum_i |x_i|, \qquad \|A\|_F = \sqrt{\sum_{ij} A_{ij}^2}$$

$$\|A\|_2 = \sigma_{\max}(A) = \sqrt{\lambda_{\max}(A^\top A)}, \qquad |\langle x, y\rangle| \le \|x\|_2 \|y\|_2$$

**矩阵与迹**（第 17.2–17.3 节）

$$(AB)^\top = B^\top A^\top, \qquad (AB)^{-1} = B^{-1} A^{-1}, \qquad \operatorname{tr}(AB) = \operatorname{tr}(BA)$$

$$\operatorname{tr}(A) = \sum_i \lambda_i, \qquad \det(A) = \prod_i \lambda_i, \qquad \|A\|_F^2 = \operatorname{tr}(A^\top A) = \sum_i \sigma_i^2$$

**谱分解与 SVD**（第 17.3–17.5 节）

$$A = Q \Lambda Q^\top \quad (A = A^\top), \qquad A = U \Sigma V^\top, \qquad A^{+} = V \Sigma^{+} U^\top$$

**二次型与梯度**

$$A \succeq 0 \iff x^\top A x \ge 0\ \ \forall x, \qquad \nabla_x\, x^\top A x = (A + A^\top) x, \qquad \nabla_x^2\, x^\top A x = A + A^\top$$

$$\nabla_x\, b^\top x = b, \qquad \nabla_x\, \|x\|_2 = \frac{x}{\|x\|_2}, \qquad \nabla_x\, \|Ax - b\|_2^2 = 2 A^\top (Ax - b)$$

## 2. 微积分与自动微分（第 18 章）

**链式法则与 Jacobian**

$$\frac{d}{dx} f(g(x)) = f'(g(x))\, g'(x), \qquad J_{ij} = \frac{\partial y_i}{\partial x_j}, \qquad J_{f \circ g} = J_f(g(x))\, J_g(x)$$

**多元 Taylor 展开**

$$f(x + \epsilon) = f(x) + \epsilon^\top \nabla f(x) + \tfrac{1}{2} \epsilon^\top H(x) \epsilon + o(\|\epsilon\|^2), \qquad H_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}$$

**反向传播**（第 4.3 节、第 18.3 / 18.5 节）

$$z^l = W^l h^{l-1} + b^l, \qquad h^l = \phi(z^l), \qquad \delta^L = \frac{\partial \ell}{\partial z^L}$$

$$\delta^l = \left( (W^{l+1})^\top \delta^{l+1} \right) \odot \phi'(z^l), \qquad \frac{\partial \ell}{\partial W^l} = \delta^l (h^{l-1})^\top, \qquad \frac{\partial \ell}{\partial b^l} = \delta^l$$

**Softmax 的 Jacobian**

$$\sigma(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}, \qquad \frac{\partial \sigma_i}{\partial z_j} = \sigma_i (\delta_{ij} - \sigma_j)$$

## 3. 优化（第 13、19、22 章）

**基本概念**（第 19.1–19.4 节）

$$f(\lambda x + (1-\lambda) y) \le \lambda f(x) + (1-\lambda) f(y)\quad (\text{凸函数})$$

$$\|\nabla f(x) - \nabla f(y)\| \le L \|x - y\|\quad (L\text{-光滑}), \qquad f(y) \ge f(x) + \nabla f(x)^\top (y-x) + \frac{\mu}{2}\|y-x\|^2\quad (\mu\text{-强凸})$$

$$\kappa = \frac{L}{\mu}\quad (\text{条件数})$$

**梯度下降与收敛**（第 13.1–13.2 节）

$$x_{t+1} = x_t - \eta \nabla f(x_t)$$

光滑凸且 $0 < \eta \le 1/L$ 时 $f(x_t) - f(x^*) \le \frac{\|x_0 - x^*\|^2}{2\eta t}$；$\mu$-强凸时取 $\eta = 1/L$ 有线性收敛 $f(x_t)-f(x^*) \le (1 - \mu/L)^t \cdot \frac{L}{2}\|x_0-x^*\|^2$。

**随机梯度下降（SGD）**

$$g_t = \nabla f_i(x_t), \qquad \mathbb{E}[g_t \mid x_t] = \nabla f(x_t), \qquad x_{t+1} = x_t - \eta_t g_t$$

**动量与自适应方法**（第 13.4–13.6 节）

$$v_t = \beta v_{t-1} + g_t, \qquad x_{t+1} = x_t - \eta v_t$$

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$

$$\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1-\beta_2^t}, \qquad \theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} \quad (\text{Adam})$$

**牛顿法与约束优化**

$$x_{t+1} = x_t - H(x_t)^{-1} \nabla f(x_t)$$

$$\mathcal{L}(x,\lambda,\mu) = f(x) + \sum_i \lambda_i g_i(x) + \sum_j \mu_j h_j(x),\qquad \lambda_i \ge 0,\ \lambda_i g_i(x) = 0 \quad (\text{KKT 互补松弛})$$

## 4. 概率与统计（第 20、24、25 章）

**期望、方差与协方差**

$$\mathbb{E}[X] = \sum_x x\, p(x), \qquad \operatorname{Var}(X) = \mathbb{E}[(X - \mathbb{E}X)^2] = \mathbb{E}[X^2] - (\mathbb{E}X)^2$$

$$\operatorname{Cov}(X,Y) = \mathbb{E}[(X-\mathbb{E}X)(Y-\mathbb{E}Y)], \qquad \mathbb{E}[\|X\|^2] = \operatorname{Var}(X) + \|\mathbb{E}X\|^2$$

**贝叶斯公式、MLE 与 MAP**

$$p(\theta \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \theta) p(\theta)}{p(\mathcal{D})}, \qquad \theta_{\mathrm{ML}} = \arg\max_\theta \prod_i p(x_i \mid \theta), \qquad \theta_{\mathrm{MAP}} = \arg\max_\theta \left(\log p(\mathcal{D}\mid\theta) + \log p(\theta)\right)$$

**常见分布**

$$\mathcal{N}(x; \mu, \sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right), \qquad p(x) = |\det A|^{-1/2} (2\pi)^{-d/2} \exp\!\left(-\tfrac{1}{2}(x-\mu)^\top A^{-1}(x-\mu)\right)$$

$$p(x \mid \theta) = h(x) \exp\!\left(\langle \eta(\theta), T(x)\rangle - A(\theta)\right) \quad (\text{指数族})$$

**集中不等式与极限定理**

$$\mathbb{P}(X \ge t) \le \frac{\mathbb{E}X}{t}, \qquad \mathbb{P}(|X - \mathbb{E}X| \ge t) \le \frac{\operatorname{Var}(X)}{t^2} \quad (\text{Markov / Chebyshev})$$

$$\mathbb{P}\!\left(\left|\bar{X}_n - \mathbb{E}X\right| \ge t\right) \le 2\exp\!\left(-\frac{2n t^2}{(b-a)^2}\right)\quad (X_i \in [a,b],\ \text{Hoeffding})$$

$$\frac{\sqrt{n}(\bar{X}_n - \mu)}{\sigma} \xrightarrow{d} \mathcal{N}(0,1) \quad (\text{中心极限定理})$$

**高斯过程**（第 24 章）

$$f \sim \mathcal{GP}(m, k), \qquad f(\mathbf{x}) \mid \mathcal{D} \sim \mathcal{N}(\mu(\mathbf{x}), \sigma^2(\mathbf{x}))$$

$$\mu(\mathbf{x}) = k(\mathbf{x}, X)\,(K + \sigma_n^2 I)^{-1} \mathbf{y}, \qquad \sigma^2(\mathbf{x}) = k(\mathbf{x}, \mathbf{x}) - k(\mathbf{x}, X)\,(K + \sigma_n^2 I)^{-1} k(X, \mathbf{x})$$

## 5. 信息论与散度（第 21 章）

**熵与互信息**

$$H(X) = -\sum_x p(x) \log p(x), \qquad H(X \mid Y) = -\sum_{x,y} p(x,y) \log p(x \mid y)$$

$$I(X; Y) = H(X) - H(X \mid Y) = H(X) + H(Y) - H(X, Y) = D_{\mathrm{KL}}(p(x,y) \,\|\, p(x) p(y))$$

**KL 散度、交叉熵与 JS 散度**

$$D_{\mathrm{KL}}(p \,\|\, q) = \sum_x p(x) \log \frac{p(x)}{q(x)} \ge 0, \qquad H(p, q) = -\sum_x p(x) \log q(x) = H(p) + D_{\mathrm{KL}}(p \,\|\, q)$$

$$D_{\mathrm{JS}}(p \,\|\, q) = \tfrac{1}{2} D_{\mathrm{KL}}\!\left(p \,\|\, \tfrac{p+q}{2}\right) + \tfrac{1}{2} D_{\mathrm{KL}}\!\left(q \,\|\, \tfrac{p+q}{2}\right)$$

**f-散度与对比估计**

$$D_f(p \,\|\, q) = \sum_x q(x)\, f\!\left(\frac{p(x)}{q(x)}\right)$$

$$D_{\mathrm{KL}}(p \,\|\, q) = \sup_{T} \left( \mathbb{E}_{x \sim p}[T(x)] - \log \mathbb{E}_{x \sim q}[e^{T(x)}] \right) \quad (\text{Donsker–Varadhan / MINE})$$

$$\mathcal{L}_{\mathrm{InfoNCE}} = -\log \frac{\exp(\operatorname{sim}(z, z^+) / \tau)}{\exp(\operatorname{sim}(z, z^+)/\tau) + \sum_{j=1}^{K} \exp(\operatorname{sim}(z, z_j^-)/\tau)}$$

数据处理的直观含义：对任意马尔可夫链 $X \to Y \to Z$ 有 $I(X; Z) \le I(X; Y)$。

## 6. 深度学习核心公式

**线性回归与 softmax 分类**（第 2–3 章）

$$\ell(\mathbf{w}, b) = \frac{1}{2n}\sum_{i=1}^n (\mathbf{w}^\top \mathbf{x}^{(i)} + b - y^{(i)})^2, \qquad \mathbf{w}^* = (X^\top X)^{-1} X^\top \mathbf{y}$$

$$\hat{\mathbf{y}} = \operatorname{softmax}(\mathbf{o}), \qquad \ell(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_k y_k \log \hat{y}_k, \qquad \frac{\partial \ell}{\partial \mathbf{o}} = \hat{\mathbf{y}} - \mathbf{y}$$

**多层感知机与激活函数**（第 4 章）

$$\mathbf{h} = \phi(W_1 \mathbf{x} + \mathbf{b}_1), \qquad \mathbf{o} = W_2 \mathbf{h} + \mathbf{b}_2, \qquad \operatorname{ReLU}(x) = \max(0, x)$$

$$\sigma(x) = \frac{1}{1+e^{-x}},\quad \sigma'(x) = \sigma(x)(1-\sigma(x)); \qquad \tanh'(x) = 1 - \tanh^2(x)$$

**卷积与归一化**（第 6–7 章）

$$H_{\mathrm{out}} = \left\lfloor \frac{H - k + 2p}{s} \right\rfloor + 1, \qquad W_{\mathrm{out}} = \left\lfloor \frac{W - k + 2p}{s} \right\rfloor + 1$$

$$\operatorname{BN}(x) = \gamma \odot \frac{x - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}} + \beta, \qquad \operatorname{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$

**注意力与 Transformer**（第 10–11 章）

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

$$\operatorname{MultiHead}(X) = \operatorname{Concat}(\operatorname{head}_1, \dots, \operatorname{head}_h) W^O, \qquad \operatorname{head}_i = \operatorname{Attention}(X W_i^Q, X W_i^K, X W_i^V)$$

$$\operatorname{PE}_{(pos, 2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right), \qquad \operatorname{PE}_{(pos, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)$$

$$\text{KV cache 显存（字节）} \approx 2 \times L \times n_{\mathrm{kv}} \times d_{\mathrm{head}} \times b \times T \times \text{精度字节数}$$

**参数高效微调与偏好优化**（第 34–35 章）

$$\Delta W = B A, \qquad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times k},\ r \ll \min(d,k) \quad (\text{LoRA})$$

$$\mathcal{L}_{\mathrm{DPO}} = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}\right)\right]$$

$$\mathcal{L}^{\mathrm{CLIP}}(\theta) = -\mathbb{E}\!\left[\log \frac{\exp(\operatorname{sim}(x_i, y_i)/\tau)}{\sum_j \exp(\operatorname{sim}(x_i, y_j)/\tau)} + \log \frac{\exp(\operatorname{sim}(x_i, y_i)/\tau)}{\sum_j \exp(\operatorname{sim}(x_j, y_i)/\tau)}\right]$$

**强化学习与策略梯度**（第 26–27、35 章）

$$V^\pi(s) = \mathbb{E}_\pi\!\left[\sum_{t=0}^{\infty} \gamma^t r_t \mid s_0 = s\right], \qquad Q^\pi(s,a) = \mathbb{E}_\pi\!\left[r_0 + \gamma V^\pi(s_1) \mid s_0=s, a_0=a\right]$$

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\!\left[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, \hat{A}_t\right], \qquad \mathcal{L}^{\mathrm{CLIP}}(\theta) = \mathbb{E}\!\left[\min\!\left(r_t \hat{A}_t,\ \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]$$

**生成模型**（第 47、60–64 章）

$$\log p(x) \ge \mathbb{E}_{q(z \mid x)}\!\left[\log p(x \mid z)\right] - D_{\mathrm{KL}}\!\left(q(z \mid x) \,\|\, p(z)\right) \quad (\text{VAE / ELBO})$$

$$\min_G \max_D\ \mathbb{E}_{x \sim p_{\mathrm{data}}}[\log D(x)] + \mathbb{E}_{z \sim p(z)}[\log(1 - D(G(z)))] \quad (\text{GAN})$$

$$q(x_t \mid x_0) = \mathcal{N}\!\left(x_t; \sqrt{\bar{\alpha}_t}\, x_0, (1 - \bar{\alpha}_t) I\right), \qquad \mathcal{L}_{\mathrm{DDPM}} = \mathbb{E}_{x_0, \epsilon, t}\!\left[\|\epsilon - \epsilon_\theta(x_t, t)\|^2\right]$$

$$\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{t, x_0, x_1}\!\left[\|v_\theta(x_t, t) - (x_1 - x_0)\|^2\right], \qquad x_t = (1-t) x_0 + t x_1 \quad (\text{flow matching})$$

## 7. 复杂度速查

| 模块 | 典型时间复杂度 | 说明 |
|---|---|---|
| 自注意力（序列长 $n$，维度 $d$） | $O(n^2 d)$ | 长序列的主要瓶颈；FlashAttention 降的是显存与 IO，不改变渐近复杂度 |
| 状态空间模型（SSM） | $O(n d)$ 递推 / $O(n \log n)$ 并行扫描 | 第 12 章；选择性机制会增加门控开销 |
| 卷积层（输出尺寸 $m \times m$，核 $k \times k$，通道 $c_{in}, c_{out}$） | $O(m^2 k^2 c_{in} c_{out})$ | 第 6–7 章；可用 im2col 或 FFT 优化 |
| 混合专家（MoE）前向 | 每个 token 仅激活 $k$ 个专家 | 总参数量大、激活参数量小；代价是负载均衡与通信 |
| 训练算力估算 | 约 $6 N D$ FLOPs | $N$ 为可训练参数量，$D$ 为训练 token 数（前向 2、反向 4 的常用估算） |
| 自回归解码一步 | $O(n d^2 + n^2 d)$ | 加上 KV cache 访存后往往受显存带宽限制 |

## 8. 常用记号约定

- $\mathbf{x}$（粗体小写）表示向量，$X$ 或 $\mathbf{X}$（粗体大写）表示矩阵，$x_i$ 表示第 $i$ 个分量，$x^{(i)}$ 表示第 $i$ 个样本。
- $\odot$ 表示逐元素乘积（Hadamard 积），$\sigma(\cdot)$ 在概率语境中是 Sigmoid，在分类语境中也常用来表示 softmax；本表按上下文分别注明。
- $\log$ 在信息论公式中默认以 2 为底（单位为比特），在连续分布与优化中通常以 $e$ 为底；底数只差一个常数因子，不影响 argmax 与散度的非负性。
