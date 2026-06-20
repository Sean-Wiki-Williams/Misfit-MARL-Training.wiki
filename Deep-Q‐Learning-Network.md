# `DQN_Logic` Documentation

The `DQN_Logic` class implements a clean, production-ready version of the classic **Deep Q-Network (DQN)** algorithm. It features an **Experience Replay Buffer** to break data correlation, a decoupled **Target Network** for structural training stability, an **$\epsilon$-greedy policy** for balanced exploration, and a **Huber Loss (Smooth L1 Loss)** function for handling temporal difference (TD) error spikes cleanly.

---

## 1. Overview
Deep Q-Learning extends traditional tabular Q-learning by leveraging a neural network to approximate optimal action-value functions. 

To overcome policy oscillations and gradient divergence common in deep reinforcement learning, this implementation includes two critical modern structural components:
1. **Experience Replay Memory:** Caches transitions $(s, a, r, s', \text{done})$ inside a fixed-capacity circular buffer (`deque`). Batches are randomly sampled from memory during training steps to ensure independent and identically distributed (i.i.d.) inputs.
2. **Decoupled Target Network:** Maintains an independent network clone ($\theta^{-}$) to compute baseline target values. This target network remains frozen and synchronizes parameters with the primary online network ($\theta$) at designated step thresholds, preventing data pursuit loops.

---

## 2. Mathematical Foundation

The framework minimizes the temporal difference (TD) error using a robust Huber Loss function applied over a sampled batch of size $N$:

$$L = \frac{1}{N} \sum_{i=1}^{N} \mathcal{L}_{\delta}\left(Q(s_i, a_i; \theta) - Y_i\right)$$

### Temporal Difference (TD) Target
For each transition, the target value $Y_i$ is computed based on whether the next state $s'_i$ is a terminal state:

$$Y_i = \begin{cases} r_i & \text{if } \text{done}_i \text{ is true} \\ r_i + \gamma \cdot \max_{a'} Q(s'_i, a'; \theta^{-}) & \text{if } \text{done}_i \text{ is false} \end{cases}$$

Where:
* $Q(s_i, a_i; \theta)$ represents the current action-value output from the primary online network.
* $Q(s'_i, a'; \theta^{-})$ represents the action-value output from the frozen target network.
* $\gamma$ is the reward discount factor parameter (`gamma`).

### Optimization Loss Metric
The Huber loss ($\mathcal{L}_{\delta}$) switches dynamically between a squared error or an absolute error model to neutralize gradient explosion caused by outlying target spikes:

$$\mathcal{L}_{\delta}(x) = \begin{cases} \frac{1}{2} x^2 & \text{if } |x| \le 1 \\ |x| - \frac{1}{2} & \text{otherwise} \end{cases}$$

---

## 3. API Reference & Parameters

### Initialization Matrix & Core Methods

| Parameter / Method | Type / Signature | Default / Return | Description |
| :--- | :--- | :--- | :--- |
| `state_size` | `int` | *Required* | Dimensionality of the incoming observation space vector. |
| `action_space` | `int` | *Required* | Total number of discrete actions available to sample. |
| `learning_rate` | `float` | `0.0005` | Learning rate parameter mapping the Adam optimizer bounds. |
| `gamma` | `float` | `0.99` | Discount factor ($\gamma$) weighing future cumulative rewards. |
| `epsilon` | `float` | `1.0` | Initial exploration probability ($\epsilon$) under the $\epsilon$-greedy strategy. |
| `train_set_size` | `int` | `50000` | Maximum tracking size capacity for the internal Replay Memory buffer. |
| `batch_size` | `int` | `64` | Sub-sample array length drawn out during model updating loops. |
| `target_update_steps` | `int` | `500` | Frequency interval step constraint to sync weights into Target Network. |
| `hidden_layer_sizes` | `tuple` | `(128, 128)` | Architecture configuration defining sequential linear layers. |
| `get_action(state)` | Method | `int` | Selects a discrete action matching the current state via $\epsilon$-greedy logic. |