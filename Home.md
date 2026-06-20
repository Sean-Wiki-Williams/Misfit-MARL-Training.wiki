<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>ReinforcePolicy Wiki Home</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <style>
    body { font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 2rem; line-height: 1.6; }
    h1, h2, h3 { margin-top: 1.5rem; }
    code { background: #f4f4f4; padding: 2px 4px; border-radius: 3px; }
    pre { background: #f4f4f4; padding: 1rem; border-radius: 4px; overflow-x: auto; }
    ul { margin-left: 1.5rem; }
  </style>
</head>
<body>

  <h1>Welcome to the ReinforcePolicy Wiki</h1>
  <p>
    This wiki provides a complete reference for the <code>ReinforcePolicy</code> class — a clean, modular
    implementation of the REINFORCE policy‑gradient algorithm for discrete‑action reinforcement learning.
    It includes documentation, usage examples, design notes, and upgrade paths toward more advanced
    algorithms like A2C and PPO.
  </p>

  <h2>What This Project Is</h2>
  <p>This repository implements a vanilla REINFORCE agent with:</p>
  <ul>
    <li>Multi‑layer perceptron policy network</li>
    <li>Categorical action sampling</li>
    <li>Entropy regularization</li>
    <li>Discounted return computation</li>
    <li>Return normalization</li>
    <li>Gradient clipping</li>
    <li>Save/load support</li>
  </ul>
  <p>It is designed to be:</p>
  <ul>
    <li>Minimal — easy to read and modify</li>
    <li>Modular — each component is isolated and extendable</li>
    <li>Educational — ideal for learning policy gradients</li>
    <li>Practical — stable enough for small RL tasks</li>
  </ul>

  <h2>Wiki Contents</h2>
  <ul>
    <li><strong>1. Getting Started</strong>
      <ul>
        <li>Installation</li>
        <li>Dependencies</li>
        <li>Basic training loop</li>
        <li>Example: CartPole</li>
      </ul>
    </li>
    <li><strong>2. ReinforcePolicy Class Documentation</strong>
      <ul>
        <li>Constructor parameters</li>
        <li>Network architecture</li>
        <li>Action sampling</li>
        <li>Reward storage</li>
        <li>Return computation</li>
        <li>Learning update</li>
        <li>Saving &amp; loading</li>
      </ul>
    </li>
    <li><strong>3. Theory Overview</strong>
      <ul>
        <li>REINFORCE objective</li>
        <li>Policy gradient derivation</li>
        <li>Entropy regularization</li>
        <li>Return normalization</li>
        <li>Why REINFORCE is high‑variance</li>
      </ul>
    </li>
    <li><strong>4. Design Decisions</strong>
      <ul>
        <li>Why logits instead of softmax</li>
        <li>Why episode‑based updates</li>
        <li>Why gradient clipping</li>
        <li>Why entropy bonus</li>
      </ul>
    </li>
    <li><strong>5. Limitations</strong>
      <ul>
        <li>High variance</li>
        <li>Slow learning on long‑horizon tasks</li>
        <li>No baseline network</li>
        <li>Not ideal for multi‑agent setups</li>
      </ul>
    </li>
    <li><strong>6. Upgrade Paths</strong>
      <ul>
        <li>Add a value network (A2C)</li>
        <li>Add clipped objective (PPO)</li>
        <li>Add GAE (Generalized Advantage Estimation)</li>
        <li>Add continuous‑action Gaussian policy</li>
        <li>Multi‑agent shared‑policy PPO</li>
      </ul>
    </li>
    <li><strong>7. Examples &amp; Tutorials</strong>
      <ul>
        <li>Training on CartPole</li>
        <li>Training on MountainCar</li>
        <li>Logging with TensorBoard</li>
        <li>Saving &amp; loading checkpoints</li>
      </ul>
    </li>
    <li><strong>8. FAQ</strong>
      <ul>
        <li>Why does REINFORCE learn slowly?</li>
        <li>Why normalize returns?</li>
        <li>Why use entropy?</li>
        <li>Why does my loss explode?</li>
      </ul>
    </li>
  </ul>

  <h2>Quick Start</h2>

  <h3>Install Dependencies</h3>
  <pre><code>pip install torch numpy</code></pre>

  <h3>Basic Usage</h3>
  <pre><code>from reinforce_policy import ReinforcePolicy
import gym

env = gym.make("CartPole-v1")
policy = ReinforcePolicy(state_size=4, action_space=2)

for episode in range(500):
    state = env.reset()
    done = False

    while not done:
        action = policy.get_action(state)
        next_state, reward, done, _ = env.step(action)
        policy.remember_reward(reward)
        state = next_state

    did_learn, loss = policy.learn()
    print(f"Episode {episode}, Loss: {loss:.4f}")</code></pre>

  <h2>Algorithm Summary</h2>
  <p>
    The agent learns by maximizing expected return:
  </p>
  <p><code>J(θ) = E[G_t · log π_θ(a_t | s_t)]</code></p>
  <p>
    Where:
  </p>
  <ul>
    <li><code>G_t</code> is the discounted return</li>
    <li><code>π_θ</code> is the policy network</li>
    <li>Entropy encourages exploration</li>
    <li>Returns are normalized to reduce variance</li>
  </ul>

  <h2>File Structure</h2>
  <pre><code>/docs
    Home.md
    ReinforcePolicy.md
/src
    reinforce_policy.py
/examples
    train_cartpole.py</code></pre>

  <h2>Contributing</h2>
  <p>Contributions are welcome. Ideas include:</p>
  <ul>
    <li>Adding a value network (A2C)</li>
    <li>Implementing PPO</li>
    <li>Adding continuous‑action support</li>
    <li>Adding multi‑agent training examples</li>
    <li>Improving logging &amp; visualization</li>
  </ul>

</body>
</html>

