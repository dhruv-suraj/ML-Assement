"""
Evaluation and demonstration script for trained agents.
"""
import argparse
import numpy as np
from typing import Dict

from environment import ExpertEvaluationEnv
from agent import DQNAgent, HeuristicAgent
from data_generator import CandidateDataGenerator


def print_candidate_analysis(profile_vector: np.ndarray, action: int,
                             ground_truth: bool, fraud_type: str):
    """Print detailed analysis of a candidate evaluation."""
    action_names = ['FLAG (Reject)', 'PASS (Accept)', 'PROBE (Investigate)']
    action_emojis = ['', '', '']

    print("\n" + "=" * 70)
    print("CANDIDATE EVALUATION")
    print("=" * 70)

    # Feature analysis
    print("\n Profile Features:")
    print(f"  Skill Addition Velocity:    {profile_vector[0]:>6.2f} skills/month")
    print(f"  Buzzword Density Delta:     {profile_vector[1]:>6.2f}")
    print(f"  Retroactive Edits:          {int(profile_vector[2]):>6d} edits")
    print(f"  Specificity Score:          {profile_vector[3]:>6.2%}")
    print(f"  Anti-Pattern Presence:      {profile_vector[4]:>6.2%}")
    print(f"  Semantic Alignment:         {profile_vector[5]:>6.2%}")
    print(f"  GitHub Activity:            {profile_vector[6]:>6.2%}")
    print(f"  StackOverflow Activity:     {profile_vector[7]:>6.2%}")
    print(f"  Content Originality:        {profile_vector[8]:>6.2%}")
    print(f"  Days Since Profile Update:  {int(profile_vector[9]):>6d} days")
    print(f"  Response Time Variance:     {profile_vector[10]:>6.1f} seconds")
    print(f"  Skill Claim Duration:       {int(profile_vector[11]):>6d} days")

    # Red flags
    print("\n  Red Flag Analysis:")
    red_flags = []

    if profile_vector[0] > 5.0:
        red_flags.append(f"  • Suspiciously high skill velocity ({profile_vector[0]:.1f} skills/month)")
    if profile_vector[2] > 3:
        red_flags.append(f"  • Many retroactive edits ({int(profile_vector[2])})")
    if profile_vector[3] < 0.4:
        red_flags.append(f"  • Low specificity in answers ({profile_vector[3]:.1%})")
    if profile_vector[4] < 0.3:
        red_flags.append(f"  • No discussion of mistakes/learnings ({profile_vector[4]:.1%})")
    if profile_vector[6] < 0.2 and profile_vector[7] < 0.2:
        red_flags.append(f"  • Minimal online technical presence")
    if profile_vector[10] < 8.0:
        red_flags.append(f"  • Suspiciously consistent response times ({profile_vector[10]:.1f}s)")
    if profile_vector[11] < 60:
        red_flags.append(f"  • Very recent skill claims ({int(profile_vector[11])} days)")

    if red_flags:
        for flag in red_flags:
            print(flag)
    else:
        print("   No major red flags detected")

    # Decision
    print(f"\n Agent Decision: {action_emojis[action]} {action_names[action]}")
    print(f"  Ground Truth:    {' FRAUD' if ground_truth else ' GENUINE'} ({fraud_type})")

    # Outcome
    correct = (action == 0 and ground_truth) or (action == 1 and not ground_truth)
    if action == 2:
        print(f" Outcome:         PROBE initiated for further verification")
    elif correct:
        print(f" Outcome:         CORRECT decision!")
    else:
        if action == 0 and not ground_truth:
            print(f" Outcome:         FALSE POSITIVE (Rejected qualified candidate)")
        else:
            print(f" Outcome:         FALSE NEGATIVE (Accepted fraudulent candidate)")

    print("=" * 70)


def interactive_demo(agent, env: ExpertEvaluationEnv, num_samples: int = 5):
    """Run interactive demo showing agent decisions."""
    print("\n" + "=" * 70)
    print("INTERACTIVE AGENT DEMONSTRATION")
    print("=" * 70)
    print(f"Showing {num_samples} random evaluations...\n")

    for i in range(num_samples):
        state, info = env.reset()
        action = agent.select_action(state, evaluation=True)

        print_candidate_analysis(
            profile_vector=state,
            action=action,
            ground_truth=info['is_fraud'],
            fraud_type=info['fraud_type']
        )

        if i < num_samples - 1:
            input("\nPress Enter for next candidate...")


def stress_test(agent, fraud_rate: float = 0.5, num_episodes: int = 100):
    """
    Stress test agent with different fraud rates.

    Args:
        agent: Agent to test
        fraud_rate: Fraud rate to test with
        num_episodes: Number of test episodes
    """
    print(f"\n Stress Test: {fraud_rate:.0%} fraud rate")
    print("-" * 70)

    env = ExpertEvaluationEnv(dataset_size=num_episodes, fraud_rate=fraud_rate, seed=9999)
    env.reset_statistics()

    for _ in range(num_episodes):
        state, info = env.reset()
        action = agent.select_action(state, evaluation=True)
        env.step(action)

    stats = env.get_statistics()

    print(f"Accuracy:  {stats['accuracy']:>6.2%}")
    print(f"Precision: {stats['precision']:>6.2%}")
    print(f"Recall:    {stats['recall']:>6.2%}")
    print(f"F1 Score:  {stats['f1_score']:>6.2%}")
    print(f"FP Rate:   {stats['false_positive_rate']:>6.2%}")
    print(f"FN Rate:   {stats['false_negative_rate']:>6.2%}")


def main():
    """Main evaluation script."""
    parser = argparse.ArgumentParser(description='Evaluate trained RL agent')
    parser.add_argument('--model-path', type=str, default='models/dqn_agent.pt',
                       help='Path to trained model')
    parser.add_argument('--mode', type=str, default='demo',
                       choices=['demo', 'stress', 'compare'],
                       help='Evaluation mode')
    parser.add_argument('--num-samples', type=int, default=5,
                       help='Number of samples for demo mode')
    parser.add_argument('--seed', type=int, default=123,
                       help='Random seed for evaluation')

    args = parser.parse_args()

    print("=" * 70)
    print("EXPERT FRAUD DETECTION - AGENT EVALUATION")
    print("=" * 70)

    # Create environment
    env = ExpertEvaluationEnv(dataset_size=200, fraud_rate=0.3, seed=args.seed)

    # Load trained agent
    print(f"\nLoading trained DQN agent from {args.model_path}...")
    dqn_agent = DQNAgent(state_dim=12, action_dim=3)

    try:
        dqn_agent.load(args.model_path)
        dqn_agent.epsilon = 0.0  # Disable exploration for evaluation
        print(" Model loaded successfully!")
    except FileNotFoundError:
        print(" Model not found. Using untrained agent (random policy).")
        print("   Run 'python train.py' first to train an agent.")

    if args.mode == 'demo':
        # Interactive demonstration
        interactive_demo(dqn_agent, env, num_samples=args.num_samples)

    elif args.mode == 'stress':
        # Stress test with different fraud rates
        print("\n" + "=" * 70)
        print("STRESS TEST: Performance across different fraud rates")
        print("=" * 70)

        for fraud_rate in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
            stress_test(dqn_agent, fraud_rate=fraud_rate, num_episodes=100)

    elif args.mode == 'compare':
        # Compare DQN vs Heuristic
        print("\n" + "=" * 70)
        print("COMPARISON: DQN vs Heuristic Baseline")
        print("=" * 70)

        # DQN evaluation
        print("\n DQN Agent:")
        env.reset_statistics()
        for _ in range(200):
            state, _ = env.reset()
            action = dqn_agent.select_action(state, evaluation=True)
            env.step(action)
        dqn_stats = env.get_statistics()

        # Heuristic evaluation
        print("\n📐 Heuristic Agent:")
        heuristic_agent = HeuristicAgent()
        env.reset_statistics()
        for _ in range(200):
            state, _ = env.reset()
            action = heuristic_agent.select_action(state, evaluation=True)
            env.step(action)
        heur_stats = env.get_statistics()

        # Print comparison
        print("\n" + "=" * 70)
        print(f"{'Metric':<25} {'DQN':<15} {'Heuristic':<15} {'Winner':<15}")
        print("-" * 70)

        metrics = {
            'Accuracy': 'accuracy',
            'Precision': 'precision',
            'Recall': 'recall',
            'F1 Score': 'f1_score',
            'False Positive Rate': 'false_positive_rate',
            'False Negative Rate': 'false_negative_rate'
        }

        for name, key in metrics.items():
            dqn_val = dqn_stats[key]
            heur_val = heur_stats[key]

            # Lower is better for FP/FN rates
            if 'Rate' in name:
                winner = 'DQN ' if dqn_val < heur_val else 'Heuristic'
            else:
                winner = 'DQN ' if dqn_val > heur_val else 'Heuristic'

            print(f"{name:<25} {dqn_val:<15.2%} {heur_val:<15.2%} {winner:<15}")

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE!")
    print("=" * 70)


if __name__ == "__main__":
    main()
