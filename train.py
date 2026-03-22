"""
Training script for the expert fraud detection RL agent.
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict
import argparse
from tqdm import tqdm

from environment import ExpertEvaluationEnv
from agent import DQNAgent, HeuristicAgent


class TrainingLogger:
    """Logger for tracking training metrics."""

    def __init__(self):
        self.episode_rewards: List[float] = []
        self.episode_losses: List[float] = []
        self.epsilon_history: List[float] = []
        self.accuracy_history: List[float] = []
        self.precision_history: List[float] = []
        self.recall_history: List[float] = []
        self.f1_history: List[float] = []

    def log_episode(self, reward: float, loss: float, epsilon: float, stats: Dict):
        """Log metrics for an episode."""
        self.episode_rewards.append(reward)
        self.episode_losses.append(loss)
        self.epsilon_history.append(epsilon)
        self.accuracy_history.append(stats.get('accuracy', 0.0))
        self.precision_history.append(stats.get('precision', 0.0))
        self.recall_history.append(stats.get('recall', 0.0))
        self.f1_history.append(stats.get('f1_score', 0.0))

    def plot_training_curves(self, save_path: str = 'training_curves.png'):
        """Plot training metrics."""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('Expert Fraud Detection RL Training Metrics', fontsize=16)

        # Reward
        axes[0, 0].plot(self.episode_rewards, alpha=0.3, label='Raw')
        window = 50
        if len(self.episode_rewards) > window:
            smoothed = np.convolve(self.episode_rewards, np.ones(window)/window, mode='valid')
            axes[0, 0].plot(range(window-1, len(self.episode_rewards)), smoothed,
                           label=f'Smoothed ({window} ep)', linewidth=2)
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].set_title('Episode Reward')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Loss
        axes[0, 1].plot(self.episode_losses, alpha=0.6, color='orange')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_title('Training Loss')
        axes[0, 1].grid(True, alpha=0.3)

        # Epsilon
        axes[0, 2].plot(self.epsilon_history, color='green')
        axes[0, 2].set_xlabel('Episode')
        axes[0, 2].set_ylabel('Epsilon')
        axes[0, 2].set_title('Exploration Rate (Epsilon)')
        axes[0, 2].grid(True, alpha=0.3)

        # Accuracy
        if len(self.accuracy_history) > window:
            smoothed_acc = np.convolve(self.accuracy_history, np.ones(window)/window, mode='valid')
            axes[1, 0].plot(range(window-1, len(self.accuracy_history)), smoothed_acc,
                           color='purple', linewidth=2)
        else:
            axes[1, 0].plot(self.accuracy_history, color='purple', alpha=0.6)
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].set_title('Classification Accuracy')
        axes[1, 0].set_ylim([0, 1])
        axes[1, 0].grid(True, alpha=0.3)

        # Precision & Recall
        if len(self.precision_history) > window:
            smoothed_prec = np.convolve(self.precision_history, np.ones(window)/window, mode='valid')
            smoothed_rec = np.convolve(self.recall_history, np.ones(window)/window, mode='valid')
            x_range = range(window-1, len(self.precision_history))
            axes[1, 1].plot(x_range, smoothed_prec, label='Precision', linewidth=2)
            axes[1, 1].plot(x_range, smoothed_rec, label='Recall', linewidth=2)
        else:
            axes[1, 1].plot(self.precision_history, label='Precision', alpha=0.6)
            axes[1, 1].plot(self.recall_history, label='Recall', alpha=0.6)
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].set_title('Precision & Recall')
        axes[1, 1].set_ylim([0, 1])
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        # F1 Score
        if len(self.f1_history) > window:
            smoothed_f1 = np.convolve(self.f1_history, np.ones(window)/window, mode='valid')
            axes[1, 2].plot(range(window-1, len(self.f1_history)), smoothed_f1,
                           color='red', linewidth=2)
        else:
            axes[1, 2].plot(self.f1_history, color='red', alpha=0.6)
        axes[1, 2].set_xlabel('Episode')
        axes[1, 2].set_ylabel('F1 Score')
        axes[1, 2].set_title('F1 Score')
        axes[1, 2].set_ylim([0, 1])
        axes[1, 2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nTraining curves saved to {save_path}")


def train_dqn_agent(
    env: ExpertEvaluationEnv,
    agent: DQNAgent,
    num_episodes: int = 1000,
    eval_interval: int = 100,
    verbose: bool = True
) -> TrainingLogger:
    """
    Train DQN agent on the expert evaluation environment.

    Args:
        env: Training environment
        agent: DQN agent to train
        num_episodes: Number of training episodes
        eval_interval: Interval for evaluation and logging
        verbose: Whether to print progress

    Returns:
        TrainingLogger with recorded metrics
    """
    logger = TrainingLogger()

    # Progress bar
    pbar = tqdm(range(num_episodes), desc="Training DQN Agent") if verbose else range(num_episodes)

    for episode in pbar:
        # Reset environment
        state, info = env.reset()
        episode_reward = 0.0
        episode_loss = 0.0
        steps = 0

        done = False
        while not done:
            # Select action
            action = agent.select_action(state, evaluation=False)

            # Take step
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Store experience
            agent.store_experience(state, action, reward, next_state, done)

            # Train agent
            loss = agent.train_step()

            # Update tracking
            episode_reward += reward
            episode_loss += loss
            steps += 1
            state = next_state

        # Log episode
        if episode % eval_interval == 0:
            stats = env.get_statistics()
            logger.log_episode(episode_reward, episode_loss / max(steps, 1),
                             agent.epsilon, stats)

            if verbose:
                pbar.set_postfix({
                    'reward': f'{episode_reward:.2f}',
                    'epsilon': f'{agent.epsilon:.3f}',
                    'accuracy': f'{stats["accuracy"]:.2%}',
                    'f1': f'{stats["f1_score"]:.2%}'
                })

    return logger


def evaluate_agent(
    env: ExpertEvaluationEnv,
    agent,
    num_episodes: int = 100,
    verbose: bool = True
) -> Dict:
    """
    Evaluate agent performance.

    Args:
        env: Evaluation environment
        agent: Agent to evaluate (DQN or Heuristic)
        num_episodes: Number of evaluation episodes
        verbose: Whether to print results

    Returns:
        Dictionary of evaluation metrics
    """
    env.reset_statistics()
    total_reward = 0.0

    for episode in range(num_episodes):
        state, info = env.reset()
        done = False

        while not done:
            action = agent.select_action(state, evaluation=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward
            state = next_state

    stats = env.get_statistics()
    stats['avg_reward'] = total_reward / num_episodes

    if verbose:
        print("\n" + "=" * 60)
        print("EVALUATION RESULTS")
        print("=" * 60)
        print(f"Episodes: {num_episodes}")
        print(f"Average Reward: {stats['avg_reward']:.2f}")
        print(f"Accuracy: {stats['accuracy']:.2%}")
        print(f"Precision: {stats['precision']:.2%}")
        print(f"Recall: {stats['recall']:.2%}")
        print(f"F1 Score: {stats['f1_score']:.2%}")
        print(f"False Positive Rate: {stats['false_positive_rate']:.2%}")
        print(f"False Negative Rate: {stats['false_negative_rate']:.2%}")
        print("-" * 60)
        print(f"True Positives: {stats['true_positives']}")
        print(f"True Negatives: {stats['true_negatives']}")
        print(f"False Positives: {stats['false_positives']}")
        print(f"False Negatives: {stats['false_negatives']}")
        print(f"Probe Correct: {stats['probe_correct']}")

    return stats


def main():
    """Main training script."""
    parser = argparse.ArgumentParser(description='Train RL agent for expert fraud detection')
    parser.add_argument('--episodes', type=int, default=2000, help='Number of training episodes')
    parser.add_argument('--dataset-size', type=int, default=1000, help='Training dataset size')
    parser.add_argument('--fraud-rate', type=float, default=0.3, help='Fraud rate in dataset')
    parser.add_argument('--eval-episodes', type=int, default=200, help='Number of evaluation episodes')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--save-model', type=str, default='models/dqn_agent.pt', help='Path to save model')
    parser.add_argument('--no-baseline', action='store_true', help='Skip baseline comparison')

    args = parser.parse_args()

    print("=" * 60)
    print("EXPERT FRAUD DETECTION - RL TRAINING")
    print("=" * 60)
    print(f"Training episodes: {args.episodes}")
    print(f"Dataset size: {args.dataset_size}")
    print(f"Fraud rate: {args.fraud_rate:.1%}")
    print(f"Random seed: {args.seed}\n")

    # Create environment
    print("Creating environment...")
    train_env = ExpertEvaluationEnv(
        dataset_size=args.dataset_size,
        fraud_rate=args.fraud_rate,
        seed=args.seed
    )

    eval_env = ExpertEvaluationEnv(
        dataset_size=500,
        fraud_rate=args.fraud_rate,
        seed=args.seed + 1000
    )

    # Create DQN agent
    print("Creating DQN agent...")
    dqn_agent = DQNAgent(
        state_dim=12,
        action_dim=3,
        learning_rate=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.995,
        buffer_capacity=10000,
        batch_size=64
    )

    # Train DQN agent
    print("\nTraining DQN agent...")
    logger = train_dqn_agent(
        env=train_env,
        agent=dqn_agent,
        num_episodes=args.episodes,
        eval_interval=50,
        verbose=True
    )

    # Plot training curves
    logger.plot_training_curves('training_curves.png')

    # Evaluate DQN agent
    print("\n\nEvaluating DQN agent...")
    dqn_stats = evaluate_agent(eval_env, dqn_agent, num_episodes=args.eval_episodes)

    # Baseline comparison
    if not args.no_baseline:
        print("\n\nEvaluating Heuristic Baseline...")
        heuristic_agent = HeuristicAgent()
        heuristic_stats = evaluate_agent(eval_env, heuristic_agent, num_episodes=args.eval_episodes)

        # Comparison
        print("\n" + "=" * 60)
        print("DQN vs HEURISTIC BASELINE COMPARISON")
        print("=" * 60)
        print(f"{'Metric':<25} {'DQN':<15} {'Heuristic':<15} {'Improvement':<15}")
        print("-" * 60)

        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'avg_reward']
        for metric in metrics:
            dqn_val = dqn_stats[metric]
            heur_val = heuristic_stats[metric]
            improvement = ((dqn_val - heur_val) / max(abs(heur_val), 1e-6)) * 100

            if metric == 'avg_reward':
                print(f"{metric:<25} {dqn_val:<15.2f} {heur_val:<15.2f} {improvement:>+14.1f}%")
            else:
                print(f"{metric:<25} {dqn_val:<15.2%} {heur_val:<15.2%} {improvement:>+14.1f}%")

    # Save model
    import os
    os.makedirs(os.path.dirname(args.save_model), exist_ok=True)
    dqn_agent.save(args.save_model)
    print(f"\n\nModel saved to {args.save_model}")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
