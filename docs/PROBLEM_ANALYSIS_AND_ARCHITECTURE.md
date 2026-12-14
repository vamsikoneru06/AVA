# Problem Analysis & System Architecture: Continual-Learning Personal Assistant

## 1. The Core Problem: Why RAG Is Not Continual Learning
Modern consumer AI assistants rely on **Retrieval-Augmented Generation (RAG)** to simulate long-term memory. While RAG is effective for looking up static documents, it fails as a personal learning mechanism for three reasons:
1. **Zero Behavioral Internalization:** The model's weights remain frozen. It cannot genuinely adapt its decision boundaries to a user's evolving vocabulary, slang, or workflow.
2. **Context Window Pollution:** Retrieving noisy or conflicting past snippets degrades reasoning quality and increases latency/compute cost linearly with history.
3. **Privacy & Cloud Lock-In:** Most RAG pipelines depend on remote vector databases and cloud inference.

## 2. The Stability–Plasticity Dilemma & Catastrophic Forgetting
When a standard neural network with parameters $\theta$ is trained sequentially on Phase 1 ($\mathcal{D}_1$), Phase 2 ($\mathcal{D}_2$), ..., Phase $T$ ($\mathcal{D}_T$), gradient descent optimizes exclusively for the current task loss $\mathcal{L}_t(\theta)$. Because the shared weights are overwritten to minimize $\mathcal{L}_t$, accuracy on earlier phases ($\mathcal{D}_1, \dots, \mathcal{D}_{t-1}$) collapses toward 0%.

In our empirical benchmark (`tests/test_continual_learning.py`), a naive 2-layer MLP trained sequentially across 4 personal-assistant phases suffered **total catastrophic forgetting**: Phase 1 held-out accuracy dropped to **0.00%** and overall average accuracy across all 4 phases collapsed to **1.39%**.

## 3. Our From-Scratch Hybrid Solution
To achieve both **stability** (retaining old habits) and **plasticity** (learning new workflows and one-shot slang locally), we combine four complementary mechanisms implemented entirely in pure NumPy:

### A. Dynamic Signed Feature Hashing (`ava/core/tokenizer.py`)
A fixed vocabulary breaks in continual learning whenever a user invents new slang or enters a new domain. We hash word unigrams, bigrams, and character 3-grams into a fixed $d=256$ L2-normalized vector space using signed MD5 hashing. This handles arbitrary unseen vocabulary with zero vocabulary-table retraining.

### B. Online Elastic Weight Consolidation (`ava/core/ewc.py`)
After completing each phase, we estimate the diagonal of the empirical **Fisher Information Matrix**:
$$F_i = \frac{1}{N} \sum_{n=1}^{N} \left( \frac{\partial \mathcal{L}(x_n, y_n; \theta^*)}{\partial \theta_i} \right)^2$$
During subsequent phases, we add a quadratic anchor penalty to the base loss:
$$\mathcal{L}_{\text{total}}(\theta) = \mathcal{L}_{\text{new}}(\theta) + \frac{\lambda}{2} \sum_i F_i (\theta_i - \theta_i^*)^2$$
Parameters with high Fisher importance $F_i$ are softly locked, while low-importance parameters remain free to adapt.

### C. Modular Per-Domain Low-Rank Adapters (`ava/core/layers.py`)
Each linear layer augments the shared base weight $W \in \mathbb{R}^{d_{in} \times d_{out}}$ with a lightweight domain-specific low-rank residual:
$$y = x W + b + \frac{\alpha}{r} (x A_d) B_d, \quad A_d \in \mathbb{R}^{d_{in} \times r}, \; B_d \in \mathbb{R}^{r \times d_{out}}$$
with rank $r=8$. Domain adapters isolate specialized decision boundaries for each life phase (e.g., `phase1_dev`, `phase3_travel`) without interfering with other domains.

### D. Bounded Reservoir Experience Replay (`ava/core/assistant.py`)
To prevent class-incremental bias (where softmax logits for older classes are pushed down because they never appear as positive targets in later phases), we maintain a tiny fixed-size episodic buffer ($K=80$ vectors) updated via **Reservoir Sampling**. Each mini-batch mixes 65% current-phase gradients with 35% replay gradients on the shared base weights.

### E. Hebbian Fast-Weight Associative Memory (`ava/core/fast_weights.py`)
For instant one-shot user corrections (e.g., teaching a brand-new slang command without running an epoch of backpropagation), we maintain a fast associative matrix $M \in \mathbb{R}^{d \times C}$:
$$M_t = \gamma M_{t-1} + \eta \, \hat{k}_t v_t^T$$
At inference time, $M$ contributes an additive logit bias $\hat{k} M$, enabling immediate one-shot adaptation.

## 4. Verification Summary
- **Analytical Backpropagation:** Verified against finite-difference numerical gradients (`max_err < 1e-6`) for both base weights (`W`, `b`) and LoRA adapters (`A`, `B`).
- **Continual Learning Benchmark:** Hybrid (EWC + LoRA + Replay) improved Phase 1 retention from **0.00%** to **66.67%** and overall 4-phase accuracy from **1.39%** to **43.06%**.
- **Local Persistence:** Verified bit-exact prediction match before and after saving/loading `.npz` weights.
