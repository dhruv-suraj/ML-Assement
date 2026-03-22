"""
Gym environment for the fraud detection task
Follows the standard gym API
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Tuple, Dict, Any, Optional
from data_generator import CandidateDataGenerator, CandidateProfile
from config_loader import get_config


class ExpertEvaluationEnv(gym.Env):
    """
    Environment for detecting fraudulent candidate profiles
    State = 12 features about the candidate
    Actions = FLAG (reject), PASS (accept), or PROBE (investigate further)
    Rewards based on correctness + business costs
    """

    # action space
    FLAG_ACTION = 0  # reject as fraud
    PASS_ACTION = 1  # accept as genuine
    PROBE_ACTION = 2  # needs more investigation

    def __init__(self, dataset_size: Optional[int] = None, fraud_rate: Optional[float] = None,
                 seed: Optional[int] = None):
        """Setup the environment with candidates"""
        super().__init__()

        cfg = get_config()
        # use config defaults if not specified
        if dataset_size is None:
            dataset_size = cfg.env_dataset_size
        if fraud_rate is None:
            fraud_rate = cfg.env_fraud_rate
        if seed is None:
            seed = cfg.random_seed

        self.rng = np.random.RandomState(seed)
        self.data_gen = CandidateDataGenerator(seed=seed)

        # pre-generate all candidates
        self.candidates = self.data_gen.generate_dataset(
            n_samples=dataset_size,
            fraud_rate=fraud_rate
        )
        self.idx = 0  # current position in dataset
        self.current_candidate: Optional[CandidateProfile] = None

        # gym requires us to define these
        self.action_space = spaces.Discrete(3)  # 3 actions: FLAG, PASS, PROBE

        # build observation space bounds from config
        bounds_cfg = cfg.get('environment.observation_bounds', {})
        feat_keys = [
            'skill_addition_velocity', 'buzzword_density_delta', 'retroactive_edits_count',
            'specificity_score', 'anti_pattern_presence', 'semantic_alignment_score',
            'github_activity_score', 'stackoverflow_contributions', 'content_originality_ratio',
            'days_since_profile_update', 'response_time_variance', 'skill_claim_duration'
        ]

        lows, highs = [], []
        for feat in feat_keys:
            bound = bounds_cfg.get(feat, [0.0, 1.0])
            lows.append(bound[0])
            highs.append(bound[1])

        # 12 continuous features
        self.observation_space = spaces.Box(
            low=np.array(lows, dtype=np.float32),
            high=np.array(highs, dtype=np.float32),
            dtype=np.float32
        )

        # reward values from config
        r_cfg = cfg.get('environment.rewards', {})
        self.r_correct_flag = r_cfg.get('correct_flag', 10.0)
        self.r_false_flag = r_cfg.get('false_flag', -15.0)  # ouch - rejected good candidate
        self.r_correct_pass = r_cfg.get('correct_pass', 5.0)
        self.r_false_pass = r_cfg.get('false_pass', -8.0)  # hired a fraud
        self.r_probe_fraud = r_cfg.get('probe_found_fraud', 2.0)
        self.r_probe_genuine = r_cfg.get('probe_confirmed_genuine', 1.0)
        self.r_probe_cost = r_cfg.get('probe_cost', -1.0)

        # track stats for evaluation
        self.stats = {
            'tp': 0,  # true positives
            'tn': 0,  # true negatives
            'fp': 0,  # false positives (bad!)
            'fn': 0,  # false negatives (also bad)
            'probe_correct': 0,
            'probe_incorrect': 0,
            'total_episodes': 0
        }

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """Reset environment and return initial observation."""
        super().reset(seed=seed)

        # Get next candidate
        if self.idx >= len(self.candidates):
            # Shuffle dataset for next epoch
            self.rng.shuffle(self.candidates)
            self.idx = 0

        self.current_candidate = self.candidates[self.idx]
        self.idx += 1

        observation = self.data_gen.profile_to_vector(self.current_candidate)
        info = {
            'fraud_type': self.current_candidate.fraud_type,
            'is_fraud': self.current_candidate.is_fraud
        }

        return observation, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute action and return results.

        Returns:
            observation: Next state (new candidate)
            reward: Reward for the action
            terminated: Always True (episodic)
            truncated: Always False
            info: Additional information
        """
        if self.current_candidate is None:
            raise RuntimeError("Must call reset() before step()")

        is_fraud = self.current_candidate.is_fraud
        reward = 0.0
        decision = ""

        # Compute reward based on action and ground truth
        if action == self.FLAG_ACTION:
            # Agent flagged candidate as fraud
            if is_fraud:
                # Correct! Prevented a bad hire
                reward = self.r_correct_flag
                self.stats['tp'] += 1
                decision = "CORRECT_FLAG"
            else:
                # False positive - rejected a qualified candidate (VERY COSTLY)
                reward = self.r_false_flag
                self.stats['fp'] += 1
                decision = "FALSE_FLAG"

        elif action == self.PASS_ACTION:
            # Agent passed candidate as genuine
            if not is_fraud:
                # Correct! Good candidate proceeds
                reward = self.r_correct_pass
                self.stats['tn'] += 1
                decision = "CORRECT_PASS"
            else:
                # False negative - hired a fraud (caught later, moderate cost)
                reward = self.r_false_pass
                self.stats['fn'] += 1
                decision = "FALSE_PASS"

        elif action == self.PROBE_ACTION:
            # Agent requests additional verification
            # Simulate probe outcome (e.g., live coding test reveals truth)
            # For simplicity, probe always reveals ground truth
            if is_fraud:
                # Probe correctly identified fraud
                reward = self.r_probe_fraud
                self.stats['probe_correct'] += 1
                decision = "PROBE_FOUND_FRAUD"
            else:
                # Probe confirmed genuine (but spent resources)
                reward = self.r_probe_genuine
                self.stats['probe_correct'] += 1
                decision = "PROBE_CONFIRMED_GENUINE"

        self.stats['total_episodes'] += 1

        # Episode is done after one decision
        terminated = True
        truncated = False

        info = {
            'fraud_type': self.current_candidate.fraud_type,
            'is_fraud': is_fraud,
            'decision': decision,
            'action_name': ['FLAG', 'PASS', 'PROBE'][action],
            'reward': reward
        }

        # Get next observation for next episode
        next_obs, _ = self.reset()

        return next_obs, reward, terminated, truncated, info

    def get_statistics(self) -> Dict[str, Any]:
        """Calculate eval metrics"""
        total = self.stats['total_episodes']
        if total == 0:
            return self.stats

        tp = self.stats['tp']
        tn = self.stats['tn']
        fp = self.stats['fp']
        fn = self.stats['fn']

        # compute metrics
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        acc = (tp + tn) / total if total > 0 else 0.0

        return {
            **self.stats,
            'precision': prec,
            'recall': rec,
            'f1_score': f1,
            'accuracy': acc,
            'false_positive_rate': fp / total if total > 0 else 0.0,
            'false_negative_rate': fn / total if total > 0 else 0.0,
            # include full names for compatibility
            'true_positives': tp,
            'true_negatives': tn,
            'false_positives': fp,
            'false_negatives': fn,
        }

    def reset_statistics(self):
        """Reset all statistics counters."""
        for key in self.stats:
            self.stats[key] = 0

    def render(self):
        """Optional rendering (not implemented)."""
        pass


class ProbeAwareExpertEvaluationEnv(ExpertEvaluationEnv):
    """
    Extended environment where PROBE action provides additional features.

    After PROBE, the agent gets enhanced observations (e.g., live coding results)
    and must make a final FLAG/PASS decision.
    """

    def __init__(self, dataset_size: Optional[int] = None, fraud_rate: Optional[float] = None,
                 seed: Optional[int] = None):
        super().__init__(dataset_size, fraud_rate, seed)
        self.probing_mode = False
        self.probe_results: Optional[Dict[str, float]] = None

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute action with probe support."""
        if not self.probing_mode:
            # First action
            if action == self.PROBE_ACTION:
                # Initiate probe - gather additional evidence
                self.probing_mode = True
                self.probe_results = self._conduct_probe()

                # Return enhanced observation
                base_obs = self.data_gen.profile_to_vector(self.current_candidate)
                enhanced_obs = np.concatenate([
                    base_obs,
                    [
                        self.probe_results['live_coding_score'],
                        self.probe_results['reference_check_score'],
                        self.probe_results['technical_depth_score']
                    ]
                ])

                # Small negative reward for using resources
                reward = self.r_probe_cost

                info = {
                    'fraud_type': self.current_candidate.fraud_type,
                    'is_fraud': self.current_candidate.is_fraud,
                    'decision': 'PROBE_INITIATED',
                    'action_name': 'PROBE',
                    'probe_results': self.probe_results,
                    'reward': reward
                }

                return enhanced_obs[:12], reward, False, False, info  # Truncate to match obs space
            else:
                # Direct decision (no probe)
                return super().step(action)
        else:
            # Second action after probe - must be FLAG or PASS
            if action == self.PROBE_ACTION:
                # Can't probe twice
                action = self.PASS_ACTION  # Default to pass

            self.probing_mode = False
            result = super().step(action)

            # Add probe cost to reward
            obs, reward, terminated, truncated, info = result
            reward += self.r_probe_cost
            info['used_probe'] = True

            return obs, reward, terminated, truncated, info

    def _conduct_probe(self) -> Dict[str, float]:
        """
        Simulate a probe (live coding test, reference check, etc.).

        Returns scores that correlate with ground truth.
        """
        config = get_config()
        is_fraud = self.current_candidate.is_fraud

        if is_fraud:
            # Fraud struggles in live setting
            fraud_ranges = config.get('environment.probe.fraud_ranges', {})
            live_coding_range = fraud_ranges.get('live_coding', [0.1, 0.4])
            reference_range = fraud_ranges.get('reference_check', [0.0, 0.3])
            technical_range = fraud_ranges.get('technical_depth', [0.1, 0.4])

            live_coding = self.rng.uniform(*live_coding_range)
            reference_check = self.rng.uniform(*reference_range)
            technical_depth = self.rng.uniform(*technical_range)
        else:
            # Genuine expert performs well
            genuine_ranges = config.get('environment.probe.genuine_ranges', {})
            live_coding_range = genuine_ranges.get('live_coding', [0.6, 0.95])
            reference_range = genuine_ranges.get('reference_check', [0.7, 1.0])
            technical_range = genuine_ranges.get('technical_depth', [0.65, 0.95])

            live_coding = self.rng.uniform(*live_coding_range)
            reference_check = self.rng.uniform(*reference_range)
            technical_depth = self.rng.uniform(*technical_range)

        return {
            'live_coding_score': live_coding,
            'reference_check_score': reference_check,
            'technical_depth_score': technical_depth
        }

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """Reset environment."""
        self.probing_mode = False
        self.probe_results = None
        return super().reset(seed, options)


if __name__ == "__main__":
    # Demo the environment
    print("=" * 60)
    print("EXPERT EVALUATION ENVIRONMENT DEMO")
    print("=" * 60)

    from config_loader import load_config
    config = load_config()

    env = ExpertEvaluationEnv(
        dataset_size=config.get('demo.dataset_size', 100),
        fraud_rate=config.env_fraud_rate,
        seed=config.random_seed
    )

    # Run a few random episodes
    for episode in range(5):
        obs, info = env.reset()
        print(f"\nEpisode {episode + 1}:")
        print(f"Ground Truth: {info['fraud_type']} (fraud={info['is_fraud']})")
        print(f"Observation (first 6 features): {obs[:6]}")

        # Random action
        action = env.action_space.sample()
        action_names = ['FLAG', 'PASS', 'PROBE']

        next_obs, reward, terminated, truncated, info = env.step(action)

        print(f"Action: {action_names[action]}")
        print(f"Decision: {info['decision']}")
        print(f"Reward: {reward}")

    # Show statistics
    print("\n" + "=" * 60)
    print("ENVIRONMENT STATISTICS")
    print("=" * 60)
    stats = env.get_statistics()
    print(f"Total Episodes: {stats['total_episodes']}")
    print(f"Accuracy: {stats['accuracy']:.2%}")
    print(f"Precision: {stats['precision']:.2%}")
    print(f"Recall: {stats['recall']:.2%}")
    print(f"F1 Score: {stats['f1_score']:.2%}")
    print(f"False Positive Rate: {stats['false_positive_rate']:.2%}")
