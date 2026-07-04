# Deep Q‑Learning Network (DQN) Overview

## Overview:
A Deep Q-Learning Network uses a neural network to compute the Q-Value, or Action-Value Function, Q(s, a), which quantifies how good it is to take action a in state s. This is done in an online, stepwise manner using the temporal difference equation to bootstrap the values.

$$
Q(s, a) \leftarrow 
Q(s, a) 
+ 
\Big( 
    r 
    + \gamma \max_{a'} Q(s', a') 
    - Q(s, a)
\Big)
$$

***


The challenge in calculating this value is that, when online, you are training the same network you are using, so the MLP is attempting to converge on a moving target. To overcome this, later iterations of DQN, like those implemented here, integrated a circular replay buffer so training data could be batched to improve training convergence and created two separate networks: Target Q-Network & Online Q-Network. The online network is used to calculate Q(s, a) and represents the final network to be implemented after training. The target network is used to calculate the Action-Value of the next state Q(s', a'). 

<p align="center">
<img src="https://github.com/Misfit-Robotics/Multi-Agent-Reinforcement-Learning/blob/main/Copilot_20260701_080020.png" width="600">
</p>

***

## Advantages:
	• Simplicity of implementation
	
## Disadvantages:
	• Limited to a discrete action space; cannot be used in a continuous action space.
	• Unstable in high dimensionality

***

## Execution Sequence

### Step 1: 
Declare instance of DQN with hyper parameters. 
	**Epsilon** - A hyperparameter that introduces randomity into the equation and controls the attributes of exploration by the DQN. This should be reduced over time to move from high exploration to use the model.
	**Gamma** - How much the time horizon impact decision. Higher values means future rewards have more impact. Smaller means the program is more short sighted. Must be less than one to prevent an infinite horizon.
	**Training Set Size** - The size of your buffer replay. Training batches are randomly selected from this circular buffer to balance new experiences and old

```python
     agent_policies[agent] = DQN_Logic(
            state_size=state_size,
            action_space=action_size,
            learning_rate=0.0001,
            gamma=0.97,
            epsilon=epsilon,
            train_set_size=50000,
            batch_size=64,
            target_update_steps=2000,
            hidden_layer_sizes=(128, 128),
     )
```

### Step 2: 
Save data associated with each step during execution. Because it is bootstrapping, learning could occur every iteration, but that will likely be unstable. In this case we are accomplishing it every two.

```python
	if step % 2 == 0:
    for agent in current_agents:
         trained, loss = agent_policies[agent].learn()
         if verbose and trained:
             logger.info("Agent %s trained with loss: %s", agent, loss)
```

### Step 3: 
Inside the learning loop, the buffer is sampled to create a training set that is conditioned for a tensor.
```python
        batch = random.sample(self.memory, self.batch_size)
        states      = np.vstack([b[STATE]      for b in batch]).astype(np.float32)
        next_states = np.vstack([b[NEXT_STATE] for b in batch]).astype(np.float32)
        actions     = np.array([b[ACTION]      for b in batch], dtype=np.int64)
        rewards     = np.array([b[REWARD]      for b in batch], dtype=np.float32)
        dones       = np.array([b[DONE]        for b in batch], dtype=np.float32)  
```

### Step 4: 
Q(s, a) is calculated using the Online Network.

```python
        # Online network Q(s, a)
        q_values = self.model(states_tensor)
        q_sa = q_values.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)
```

### Step 5:
 Q(s', a') is calculated using the next_state from the replay buffer run through the Target Q Network. Again, Target Q Network is used for calculating Q(s', a') to avoid chasing a moving target. Later you will see that we update the Online Model, then at certain intervals we copy Online to Target, synchronizing the two.
```python
            # Target network evaluates that action
            next_q_values = self.target_model(next_states_tensor)
            max_next_q_values = next_q_values.max(dim=1)[0]
```
###Step 6: 
We calculate target_q_values using a variant of the TD function. The (1.0-dones_tensor) is a trick to zeroize the target_q_value if the state is a Done state (i.e. 1 - True = 0 or 1-False=1).

```python
            # Calculate TD Targets: r + γ * max_a' Q(s', a') * (1 - done)
            target_q_values = rewards_tensor + self.gamma * max_next_q_values * (1.0 -  
            dones_tensor)
```
###Step 7: 
The loss is backpropagated through the online model

```python
# one gradient step
        self.model.train()
        loss = self.loss_fn(q_sa, target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
```
Step 8: At set intervals, copy the Online Model to Target to synchronize them. 