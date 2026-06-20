# 🤖 Reinforcement Learning Algorithm Library

Welcome to the documentation wiki for our Reinforcement Learning (RL) core module repository. This library houses modular, production-ready reference implementations of classic RL architectures written in PyTorch. 

---

## 🗺️ Library Directory

Select a module below to view its complete algorithmic overview, mathematical foundation, API reference, and integration blueprints.

| Algorithm | Type | Primary Strengths | Best Used For |
| :--- | :--- | :--- | :--- |
| **[`ReinforcePolicy`](./ReinforcePolicy-Documentation)** | Policy Gradient (Monte Carlo) | High stability via advantage normalization & explicit exploration tracking via entropy. | Environments with discrete action spaces requiring direct policy optimization. |
| **[`DQN_Logic`](./DQN_Logic-Documentation)** | Value-Based (Deep Q-Network) | Sample efficiency via Experience Replay & structural stability using a decoupled Target Network. | Complex discrete environments where caching past historical transitions improves convergence. |

---

## 🛠️ Global Framework Paradigms

Across both architectures, several unified design choices are maintained to ensure complete plug-and-play compatibility within your training pipelines:

### 1. Unified State Processing
Both models feature an internal `_flatten_state()` pipeline. This ensures that whether your environment outputs a structured matrix, a multi-dimensional sensory array, or a flat feature vector, the input is safely cast into a 1D `float32` NumPy array before being passed to the PyTorch linear layers.

### 2. Automatic Hardware Acceleration
You do not need to manually configure device casting. Upon initialization, both classes instantly probe your system runtime to leverage hardware acceleration:
```python
self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")