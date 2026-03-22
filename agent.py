"""
Deep Q-Network (DQN) agent for expert fraud detection.
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque, namedtuple
from typing import Tuple, List
import random


# Experience tuple for replay buffer
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


class QNetwork(nn.Module):
    """Neural network for Q-value approximation."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int] = [64, 64]):
        """
        Initialize Q-network.

        Args:
            state_dim: Dimension of state space (12 features)
            action_dim: Dimension of action space (3 actions)
            hidden_dims: List of hidden layer dimensions
        """
        super(QNetwork, self).__init__()

        layers = []
        prev_dim = state_dim

        # Build hidden layers
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))  # Light regularization
            prev_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(prev_dim, action_dim))

        self.network = nn.Sequential(*layers)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize network weights."""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.constant_(module.bias, 0.0)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            state: State tensor [batch_size, state_dim]

        Returns:
            Q-values for each action [batch_size, action_dim]
        """
        return self.network(state)


class ReplayBuffer:
    """Experience replay buffer for off-policy learning."""

    def __init__(self, capacity: int = 10000):
        """
        Initialize replay buffer.

        Args:
            capacity: Maximum number of experiences to store
        """
        self.buffer = deque(maxlen=capacity)

    def push(self, state: np.ndarray, action: int, reward: float,
             next_state: np.ndarray, done: bool):
        """Add experience to buffer."""
        experience = Experience(state, action, reward, next_state, done)
        self.buffer.append(experience)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """
        Sample random batch of experiences.

        Returns:
            Tuple of (states, actions, rewards, next_states, dones) as tensors
        """
        experiences = random.sample(self.buffer, batch_size)

        states = torch.FloatTensor([e.state for e in experiences])
        actions = torch.LongTensor([e.action for e in experiences])
        rewards = torch.FloatTensor([e.reward for e in experiences])
        next_states = torch.FloatTensor([e.next_state for e in experiences])
        dones = torch.FloatTensor([e.done for e in experiences])

        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        """Return current buffer size."""
        return len(self.buffer)


class DQNAgent:
    """Deep Q-Network agent with experience replay and target network."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        learning_rate: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        buffer_capacity: int = 10000,
        batch_size: int = 64,
        target_update_freq: int = 10,
        device: str = 'cpu'
    ):
        """
        Initialize DQN agent.

        Args:
            state_dim: Dimension of state space
            action_dim: Number of possible actions
            learning_rate: Learning rate for optimizer
            gamma: Discount factor for future rewards
            epsilon_start: Initial exploration rate
            epsilon_end: Minimum exploration rate
            epsilon_decay: Exponential decay rate for epsilon
            buffer_capacity: Replay buffer capacity
            batch_size: Batch size for training
            target_update_freq: Frequency of target network updates
            device: Device to run on ('cpu' or 'cuda')
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.device = device

        # Q-network and target network
        self.q_network = QNetwork(state_dim, action_dim).to(device)
        self.target_network = QNetwork(state_dim, action_dim).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()  # Target network is not trained directly

        # Optimizer and loss
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss

        # Replay buffer
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)

        # Training step counter
        self.training_steps = 0

    def select_action(self, state: np.ndarray, evaluation: bool = False) -> int:
        """
        Select action using epsilon-greedy policy.

        Args:
            state: Current state
            evaluation: If True, use greedy policy (no exploration)

        Returns:
            Selected action
        """
        # Epsilon-greedy exploration
        if not evaluation and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        # Greedy action selection
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            action = q_values.argmax(dim=1).item()

        return action

    def store_experience(self, state: np.ndarray, action: int, reward: float,
                        next_state: np.ndarray, done: bool):
        """Store experience in replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train_step(self) -> float:
        """
        Perform one training step.

        Returns:
            Loss value
        """
        # Need enough experiences to sample a batch
        if len(self.replay_buffer) < self.batch_size:
            return 0.0

        # Sample batch from replay buffer
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # Compute current Q-values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Compute target Q-values using target network
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(dim=1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values

        # Compute loss
        loss = self.loss_fn(current_q_values, target_q_values)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=10.0)
        self.optimizer.step()

        # Update target network periodically
        self.training_steps += 1
        if self.training_steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        return loss.item()

    def save(self, filepath: str):
        """Save model checkpoint."""
        checkpoint = {
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_steps': self.training_steps
        }
        torch.save(checkpoint, filepath)

    def load(self, filepath: str):
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.training_steps = checkpoint['training_steps']


class HeuristicAgent:
    """
    Rule-based baseline agent using heuristics.

    This agent uses hand-crafted rules to detect fraud, serving as a baseline.
    """

    def __init__(self):
        """Initialize heuristic agent."""
        pass

    def select_action(self, state: np.ndarray, evaluation: bool = False) -> int:
        """
        Select action based on heuristic rules.

        State features:
        0: skill_addition_velocity
        1: buzzword_density_delta
        2: retroactive_edits_count
        3: specificity_score
        4: anti_pattern_presence
        5: semantic_alignment_score
        6: github_activity_score
        7: stackoverflow_contributions
        8: content_originality_ratio
        9: days_since_profile_update
        10: response_time_variance
        11: skill_claim_duration

        Returns:
            Action (0=FLAG, 1=PASS, 2=PROBE)
        """
        skill_velocity = state[0]
        retroactive_edits = state[2]
        specificity = state[3]
        anti_patterns = state[4]
        github = state[6]
        days_since_update = state[9]
        response_variance = state[10]

        # Strong fraud signals - FLAG immediately
        if (skill_velocity > 6.0 and retroactive_edits > 4 and github < 0.2):
            return 0  # FLAG

        if (specificity < 0.3 and anti_patterns < 0.2 and response_variance < 8.0):
            return 0  # FLAG (LLM-assisted pattern)

        # Weak signals - PROBE for more info
        if (skill_velocity > 3.5 or retroactive_edits > 2 or specificity < 0.5):
            return 2  # PROBE

        if (github < 0.3 and days_since_update < 45):
            return 2  # PROBE

        # No strong signals - PASS
        return 1  # PASS


if __name__ == "__main__":
    # Demo the agent
    print("=" * 60)
    print("DQN AGENT DEMO")
    print("=" * 60)

    # Create agent
    agent = DQNAgent(
        state_dim=12,
        action_dim=3,
        learning_rate=1e-3,
        epsilon_start=1.0
    )

    print(f"\nAgent initialized:")
    print(f"State dimension: {agent.state_dim}")
    print(f"Action dimension: {agent.action_dim}")
    print(f"Initial epsilon: {agent.epsilon:.3f}")
    print(f"Q-network architecture:")
    print(agent.q_network)

    # Test action selection
    dummy_state = np.random.rand(12).astype(np.float32)

    print(f"\n\nTest action selection:")
    print(f"Random state: {dummy_state[:4]}...")

    # Exploration mode
    action_explore = agent.select_action(dummy_state, evaluation=False)
    print(f"Action (with exploration): {action_explore}")

    # Exploitation mode
    agent.epsilon = 0.0
    action_exploit = agent.select_action(dummy_state, evaluation=True)
    print(f"Action (greedy): {action_exploit}")

    # Test heuristic agent
    print("\n" + "=" * 60)
    print("HEURISTIC BASELINE AGENT DEMO")
    print("=" * 60)

    heuristic_agent = HeuristicAgent()

    # Genuine-looking state
    genuine_state = np.array([
        1.0,  # Low skill velocity
        0.1,  # Low buzzword delta
        0,    # No retroactive edits
        0.85, # High specificity
        0.75, # Anti-patterns present
        0.8,  # Good alignment
        0.7,  # GitHub activity
        0.6,  # StackOverflow
        0.8,  # Content originality
        180,  # Days since update
        30.0, # Response variance
        500   # Skill duration
    ], dtype=np.float32)

    # Fraud-looking state
    fraud_state = np.array([
        8.0,  # High skill velocity
        0.8,  # High buzzword delta
        6,    # Many retroactive edits
        0.25, # Low specificity
        0.1,  # No anti-patterns
        0.5,  # Weak alignment
        0.1,  # Low GitHub activity
        0.05, # Low StackOverflow
        0.2,  # Low originality
        15,   # Recent update
        5.0,  # Low response variance
        45    # Short skill duration
    ], dtype=np.float32)

    genuine_action = heuristic_agent.select_action(genuine_state)
    fraud_action = heuristic_agent.select_action(fraud_state)

    action_names = ['FLAG', 'PASS', 'PROBE']
    print(f"\nGenuine candidate -> Action: {action_names[genuine_action]}")
    print(f"Fraud candidate -> Action: {action_names[fraud_action]}")
