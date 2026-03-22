"""
Quick demonstration script - no training required.
Shows how the system detects different fraud patterns.
"""
from data_generator import CandidateDataGenerator
from agent import HeuristicAgent
import numpy as np


def print_header(text: str):
    """Print formatted header."""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)


def analyze_candidate(profile, agent, profile_idx: int):
    """Analyze and display candidate evaluation."""
    # Convert profile to vector
    generator = CandidateDataGenerator()
    state = generator.profile_to_vector(profile)

    # Get agent decision
    action = agent.select_action(state)
    action_names = ['FLAG (REJECT)', 'PASS (ACCEPT)', 'PROBE (INVESTIGATE)']
    action_colors = ['\033[91m', '\033[92m', '\033[93m']  # Red, Green, Yellow
    reset_color = '\033[0m'

    print(f"\n{'─' * 70}")
    print(f"CANDIDATE #{profile_idx}")
    print(f"{'─' * 70}")

    # Show key features
    print(f"\n Key Signals:")
    print(f"  Skill Velocity:         {state[0]:>6.2f} skills/month", end="")
    if state[0] > 5.0:
        print("    SUSPICIOUS")
    else:
        print("  ")

    print(f"  Retroactive Edits:      {int(state[2]):>6d}", end="")
    if state[2] > 3:
        print("    SUSPICIOUS")
    else:
        print("  ")

    print(f"  Specificity Score:      {state[3]:>6.2%}", end="")
    if state[3] < 0.4:
        print("    LOW (Generic Answers)")
    else:
        print("  ")

    print(f"  Anti-Pattern Presence:  {state[4]:>6.2%}", end="")
    if state[4] < 0.3:
        print("    LOW (No Mistakes Discussed)")
    else:
        print("  ")

    print(f"  GitHub Activity:        {state[6]:>6.2%}", end="")
    if state[6] < 0.2:
        print("    MINIMAL")
    else:
        print("  ")

    print(f"  Response Variance:      {state[10]:>6.1f}s", end="")
    if state[10] < 8.0:
        print("    TOO CONSISTENT (Copy-Paste?)")
    else:
        print("  ")

    # Show decision
    print(f"\n Agent Decision:  {action_colors[action]}{action_names[action]}{reset_color}")
    print(f"Ground Truth:     ", end="")

    if profile.is_fraud:
        print(f"FRAUD ({profile.fraud_type})")
    else:
        print(f"GENUINE ({profile.fraud_type})")

    # Evaluation
    correct = (action == 0 and profile.is_fraud) or (action == 1 and not profile.is_fraud)
    if action == 2:
        print(f"Outcome:         Investigation recommended")
    elif correct:
        print(f"Outcome:         CORRECT DECISION")
    else:
        if action == 0:
            print(f"Outcome:         FALSE POSITIVE (Lost qualified candidate!)")
        else:
            print(f"Outcome:         FALSE NEGATIVE (Hired fraud!)")


def main():
    """Run quick demonstration."""
    print_header("EXPERT FRAUD DETECTION SYSTEM - QUICK DEMO")

    print("\nThis demo shows how the system evaluates different candidate types.")
    print("No training required - using rule-based heuristic agent.")

    # Create agent and generator
    agent = HeuristicAgent()
    generator = CandidateDataGenerator(seed=12345)

    # Generate sample candidates
    print("\n\nGenerating sample candidates...")

    candidates = [
        ("GENUINE EXPERT", generator.generate_genuine_candidate()),
        ("LLM-ASSISTED FRAUD", generator.generate_llm_assisted_fraud()),
        ("PROFILE FABRICATION", generator.generate_profile_fabrication_fraud()),
        ("HYBRID FRAUD", generator.generate_hybrid_fraud()),
        ("GENUINE EXPERT", generator.generate_genuine_candidate()),
    ]

    # Analyze each
    for idx, (label, profile) in enumerate(candidates, 1):
        print_header(f"EXAMPLE {idx}: {label}")
        analyze_candidate(profile, agent, idx)

        if idx < len(candidates):
            input("\n\nPress Enter to continue to next candidate...")

    # Summary statistics
    print_header("DEMO COMPLETE")

    print("\n What You Just Saw:")
    print("\n  1. GENUINE candidates have:")
    print("     • Moderate skill velocity (0.5-2 skills/month)")
    print("     • High specificity in answers (concrete details)")
    print("     • Discussion of mistakes and learnings")
    print("     • Active online presence (GitHub, StackOverflow)")
    print("     • Natural response time variance")

    print("\n  2. LLM-ASSISTED frauds show:")
    print("     • Generic, polished answers (low specificity)")
    print("     • No anti-patterns (perfect answers)")
    print("     • Very consistent response times (copy-paste)")

    print("\n  3. PROFILE FABRICATION frauds show:")
    print("     • Extreme skill velocity (5-15 skills/month)")
    print("     • Many retroactive edits")
    print("     • Minimal GitHub/StackOverflow presence")
    print("     • Recent profile updates before job search")

    print("\n  4. HYBRID frauds combine both patterns")

    print("\n\n Next Steps:")
    print("  • Run 'python train.py' to train a DQN agent (learns optimal policy)")
    print("  • Run 'python evaluate.py --mode demo' for interactive evaluation")
    print("  • Run 'python evaluate.py --mode compare' to compare DQN vs Heuristic")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
