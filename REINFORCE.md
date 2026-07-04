Overview:

REINFORCE implements a policy-gradient method using the Policy Gradient Theorem to map directly from observation to action rather than using a model (Q-Value) as an intermediary. The advantage of this approach is that it can map to both discrete and continuous action spaces. 

The difference is that, whereas DQN uses bootstrapping and trains on each iteration, REINFORCE uses Monte Carlo and must complete an entire episode before V(t) can be calculated. The Value Function V(s), is the expected total future reward starting from state s or how promising is this situation overall. In contrast to Q(s, a), it is based on the state alone and not the action. 

Policy Gradient Theorem: To improve a policy, you increase the log-probability of actions that have high Q-Values (return, advantage, TD error, etc.). If you change Q(s,a) for Gt you get REINFORCE, if you use A_t  you get A2C, if you use δ_t  you get TD Actor-Critic, if you clip the gradient you get PPO, if you constrain the KL you get TRPO.

\[
\nabla_\theta J(\theta)
= \mathbb{E}_{s \sim d^{(\pi_\theta)},\, a \sim \pi_\theta}
\left[ Q^\pi(s,a)\, \nabla_\theta \log \pi_\theta(a|s) \right]
\]

| Algorithm            | Substitute for \(Q^\pi(s,a)\)                     | Description                                   |
|----------------------|---------------------------------------------------|-----------------------------------------------|
| REINFORCE            | \(G_t=\sum_{k=0}^{\infty}\gamma^k r_{t+k}\)       | Monte‑Carlo return — pure policy gradient     |
| A2C / A3C            | \(A_t = G_t - V(s_t)\)                            | Advantage function — reduces variance         |
| TD Actor‑Critic      | \(\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)\)   | TD error — bootstrapped advantage             |
| PPO                  | \(A_t^{GAE}\) with clipped gradient               | Trust region via gradient clipping            |
| TRPO                 | \(A_t^{GAE}\) with KL constraint                  | Trust region via KL divergence penalty        |
| SAC / DDPG / TD3     | \(Q(s,a) - V(s)\) or deterministic gradient       | Continuous‑action variants                    |

