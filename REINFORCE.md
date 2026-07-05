# REINFORCE Overview

## Overview:
REINFORCE implements a policy-gradient method using the Policy Gradient Theorem to map directly from observation to action rather than using a model (Q-Value) as an intermediary. The advantage of this approach is that it can map to both discrete and continuous action spaces. 

The difference is that, whereas DQN uses bootstrapping and trains on each iteration, REINFORCE uses Monte Carlo and must complete an entire episode before V(t) can be calculated. The Value Function V(s), is the expected total future reward starting from state s or how promising is this situation overall. In contrast to Q(s, a), it is based on the state alone and not the action. 

Policy Gradient Theorem: To improve a policy, you increase the log-probability of actions that have high Q-Values (return, advantage, TD error, etc.). If you change Q(s,a) for Gt you get REINFORCE, if you use A_t  you get A2C, if you use δ_t  you get TD Actor-Critic, if you clip the gradient you get PPO, if you constrain the KL you get TRPO.

$$
\nabla_{\theta} J(\theta) = \mathbb{E}_{s \sim d^{\pi_{\theta}},\; a \sim \pi_{\theta}} \left[ Q^{\pi}(s,a)\,\nabla_{\theta}\log \pi_{\theta}(a \mid s) \right]
$$


***

<p align="center">
<img src="https://github.com/Misfit-Robotics/Multi-Agent-Reinforcement-Learning/blob/main/Gemini_Generated_Image_99yzss99yzss99yz.png" width="600">
</p>

***

## Advantages:
* Can be used for a continuous action space by outputting the mean and standard deviation from a neural network rather than a discrete action space.
	
## Disadvantages:
* Data can become noisy especially in long episodes where the agent must navigate hundreds of moves because it becomes difficult to determine which move in the hundreds led to the highest gain.
* Also causes explosion of G values for equations with high reward variance.


***

## Execution Sequence

### Step 1
Forward pass of a neural network to calculate the probability of an action given a state. Note that the raw output will be logits. These must be converted to a probability distribution via a softmax operation. The distribution is then sampled based on its statistical probabilities. Entropy is calculated here as a measure of how random the environment is. Higher entropy implies higher randomness and less policy confidence. 

$$\pi_\theta(a_1 \mid s_t), \quad \pi_\theta(a_2 \mid s_t), \quad \pi_\theta(a_3 \mid s_t)$$

```python
        # Ensure state is a 1D vector of floats and convert to tensor
        state_vec = self._flatten_state(state) 
        state_tensor = torch.as_tensor(
            np.expand_dims(state_vec, axis=0),
            device=self.device,
            dtype=torch.float32,
        )
        # Forward pass - use no_grad context for inference without affecting training mode
        logits = self.policy(state_tensor)
        dist = torch.distributions.Categorical(logits=logits)

```

### Step 2

From there, compute the log probability of the chosen action.

$$\log \pi_\theta(a_t \mid s_t)$$

```python
        # Samples action based on categorical distribution defined by logits for stochastic policy
        action = dist.sample()
        # Computes log-prob and entropy for this action
        log_prob = dist.log_prob(action)  
        entropy = dist.entropy()
        return int(action.item()), log_prob.squeeze(0), entropy.squeeze(0)

```

### Step 3

We calculate $G_t$ by starting at the end of an episode then working backwards in a recursive fashion to calculate the total discounted return at each step.

$$G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k}$$

```python
        # Computes G(t) for each time step in the episode
        returns = []
        G = 0.0
        for r in reversed(self.rewards):
            G = r + self.gamma * G
            returns.append(G)
        returns.reverse()  # Calculate G from back to front, then reverse to match time steps
        returns = torch.tensor(returns, dtype=torch.float32, device=self.device)

```

### Step 4

This step is an optimization of REINFORCE that overcomes exploding gradients calculated across the entire episode. For example, if you receive 1 reward each step over a 2000-step episode, you will see large cumulative gradients. Subtracting the mean to calculate the Advantage is a way to reduce that explosive gradient variance.

$$A_t = \frac{G_t - \bar{G}}{\sigma_G + 1e^{-8}}$$

```python
        # Advantage: Normalizes returns for better training stability used in baseline REINFORCE preventing 
        # large reward swings from destabilizing learning.
        advantages = (returns - returns.mean()) / (returns.std() + 1e-8)

```

### Step 5

To encourage exploration, we also add an entropy bonus to our loss function, integrating the policy loss, an entropy coefficient, and the entropy bonus into a unified statement. The Entropy Coefficient ($\beta$) controls how strongly the agent is encouraged to maintain exploration by scaling the entropy bonus term:

$$L = L_{\text{policy}} - \beta H(\pi_\theta)$$

```python
        # Entropy Bonus: Encourages exploration by adding a term to the loss that rewards higher entropy 
        # (more randomness) in the action distribution helping prevent premature convergence.
        log_probs_tensor = torch.stack(self.log_probs)
        entropy_tensor = torch.stack(self.entropies)
        self.last_entropy_mean = float(entropy_tensor.mean().detach().item())

```

The underlying gradient ascent parameter update behaves according to the following optimization rule:

$$\theta \leftarrow \theta + \alpha G_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

```python
        # Normalize by episode length to keep loss scale consistent across variable episode lengths
        policy_loss = -(log_probs_tensor * advantages.detach()).mean()
        
        entropy_bonus = entropy_tensor.mean()
        loss = policy_loss - self.entropy_coef * entropy_bonus
        self.optimizer.zero_grad()
        loss.backward()

```