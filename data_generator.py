"""
Synthetic data generator for candidate profiles with fraud patterns.
"""
import numpy as np
from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta
from config_loader import get_config


@dataclass
class CandidateProfile:
    """Represents a candidate profile with features and ground truth label."""
    # Profile delta features
    skill_addition_velocity: float  # Skills added per month in last 6 months
    buzzword_density_delta: float  # Change in buzzword ratio (recent vs historical)
    retroactive_edits_count: int  # Number of backdated skill additions

    # Response features
    specificity_score: float  # 0-1, measures concrete details in answers
    anti_pattern_presence: float  # 0-1, discusses mistakes/workarounds
    semantic_alignment_score: float  # 0-1, answer matches question precision

    # Web signal features
    github_activity_score: float  # 0-1, normalized commit/PR activity
    stackoverflow_contributions: float  # 0-1, normalized answer count
    content_originality_ratio: float  # Original posts / Total posts

    # Temporal features
    days_since_profile_update: int  # Days since last major profile edit
    response_time_variance: float  # Std dev of answer times (seconds)
    skill_claim_duration: int  # Days between skill claim and application

    # Ground truth
    is_fraud: bool  # True if candidate is fraudulent
    fraud_type: str  # "genuine", "llm_assisted", "profile_fabrication", "hybrid"


class CandidateDataGenerator:
    """Generates synthetic candidate profiles with realistic fraud patterns."""

    def __init__(self, seed: Optional[int] = None):
        config = get_config()
        if seed is None:
            seed = config.random_seed
        self.rng = np.random.RandomState(seed)
        self.config = config

    def generate_genuine_candidate(self) -> CandidateProfile:
        """Generate a profile for a genuine expert."""
        cfg = self.config.get('data_generator.genuine', {})

        # Genuine experts add skills gradually
        skill_velocity_range = cfg.get('skill_velocity', [0.5, 2.0])
        skill_velocity = self.rng.uniform(*skill_velocity_range)

        # Modest buzzword usage, stable over time
        buzzword_delta_range = cfg.get('buzzword_delta', [-0.1, 0.2])
        buzzword_delta = self.rng.uniform(*buzzword_delta_range)

        # Rarely retroactively edit (maybe 0-1 times)
        retroactive_probs = cfg.get('retroactive_edits_probs', [0.7, 0.2, 0.05, 0.05])
        retroactive_edits = self.rng.choice([0, 0, 0, 1], p=retroactive_probs)

        # High specificity - they give concrete details
        specificity_range = cfg.get('specificity', [0.7, 0.95])
        specificity = self.rng.uniform(*specificity_range)

        # Discuss mistakes and learnings
        anti_patterns_range = cfg.get('anti_patterns', [0.6, 0.9])
        anti_patterns = self.rng.uniform(*anti_patterns_range)

        # Answer directly matches question
        semantic_range = cfg.get('semantic_alignment', [0.75, 0.95])
        semantic_alignment = self.rng.uniform(*semantic_range)

        # Active online presence for genuine experts
        github_range = cfg.get('github_activity', [0.4, 0.9])
        github_activity = self.rng.uniform(*github_range)

        stackoverflow_range = cfg.get('stackoverflow', [0.3, 0.85])
        stackoverflow = self.rng.uniform(*stackoverflow_range)

        originality_range = cfg.get('content_originality', [0.6, 0.95])
        content_originality = self.rng.uniform(*originality_range)

        # Profile updated sporadically
        days_range = cfg.get('days_since_update', [30, 365])
        days_since_update = self.rng.randint(*days_range)

        # Variable response times (thinking, typing variance)
        response_range = cfg.get('response_variance', [15, 60])
        response_variance = self.rng.uniform(*response_range)

        # Long-term skill claims
        duration_range = cfg.get('skill_duration', [180, 1800])
        skill_duration = self.rng.randint(*duration_range)

        return CandidateProfile(
            skill_addition_velocity=skill_velocity,
            buzzword_density_delta=buzzword_delta,
            retroactive_edits_count=retroactive_edits,
            specificity_score=specificity,
            anti_pattern_presence=anti_patterns,
            semantic_alignment_score=semantic_alignment,
            github_activity_score=github_activity,
            stackoverflow_contributions=stackoverflow,
            content_originality_ratio=content_originality,
            days_since_profile_update=days_since_update,
            response_time_variance=response_variance,
            skill_claim_duration=skill_duration,
            is_fraud=False,
            fraud_type="genuine"
        )

    def generate_llm_assisted_fraud(self) -> CandidateProfile:
        """Generate a profile for someone using LLM for screening answers."""
        cfg = self.config.get('data_generator.llm_assisted', {})

        # Profile might be relatively normal (real work history)
        skill_velocity_range = cfg.get('skill_velocity', [1.0, 4.0])
        skill_velocity = self.rng.uniform(*skill_velocity_range)

        # Recent buzzword spike (researched current trends)
        buzzword_delta_range = cfg.get('buzzword_delta', [0.3, 0.7])
        buzzword_delta = self.rng.uniform(*buzzword_delta_range)

        # Few retroactive edits (profile mostly genuine)
        retroactive_probs = cfg.get('retroactive_edits_probs', [0.5, 0.4, 0.1])
        retroactive_edits = self.rng.choice([0, 1, 2], p=retroactive_probs)

        # LOW SPECIFICITY - LLM answers are generic
        specificity_range = cfg.get('specificity', [0.2, 0.5])
        specificity = self.rng.uniform(*specificity_range)

        # NO ANTI-PATTERNS - LLM answers are polished
        anti_patterns_range = cfg.get('anti_patterns', [0.0, 0.3])
        anti_patterns = self.rng.uniform(*anti_patterns_range)

        # Semantic drift - answers are topically related but not precise
        semantic_range = cfg.get('semantic_alignment', [0.4, 0.7])
        semantic_alignment = self.rng.uniform(*semantic_range)

        # Web presence varies (could be real junior trying to level up)
        github_range = cfg.get('github_activity', [0.1, 0.5])
        github_activity = self.rng.uniform(*github_range)

        stackoverflow_range = cfg.get('stackoverflow', [0.1, 0.4])
        stackoverflow = self.rng.uniform(*stackoverflow_range)

        originality_range = cfg.get('content_originality', [0.3, 0.6])
        content_originality = self.rng.uniform(*originality_range)

        # Recently updated profile (preparing for job search)
        days_range = cfg.get('days_since_update', [1, 60])
        days_since_update = self.rng.randint(*days_range)

        # LOW VARIANCE - copy-pasting LLM answers quickly
        response_range = cfg.get('response_variance', [2, 10])
        response_variance = self.rng.uniform(*response_range)

        # Medium-term claims
        duration_range = cfg.get('skill_duration', [90, 540])
        skill_duration = self.rng.randint(*duration_range)

        return CandidateProfile(
            skill_addition_velocity=skill_velocity,
            buzzword_density_delta=buzzword_delta,
            retroactive_edits_count=retroactive_edits,
            specificity_score=specificity,
            anti_pattern_presence=anti_patterns,
            semantic_alignment_score=semantic_alignment,
            github_activity_score=github_activity,
            stackoverflow_contributions=stackoverflow,
            content_originality_ratio=content_originality,
            days_since_profile_update=days_since_update,
            response_time_variance=response_variance,
            skill_claim_duration=skill_duration,
            is_fraud=True,
            fraud_type="llm_assisted"
        )

    def generate_profile_fabrication_fraud(self) -> CandidateProfile:
        """Generate a profile for someone who fabricated their entire profile."""
        cfg = self.config.get('data_generator.profile_fabrication', {})

        # RAPID skill additions before job search
        skill_velocity_range = cfg.get('skill_velocity', [5.0, 15.0])
        skill_velocity = self.rng.uniform(*skill_velocity_range)

        # MASSIVE buzzword spike
        buzzword_delta_range = cfg.get('buzzword_delta', [0.6, 1.2])
        buzzword_delta = self.rng.uniform(*buzzword_delta_range)

        # MANY retroactive edits
        retroactive_range = cfg.get('retroactive_edits', [3, 12])
        retroactive_edits = self.rng.randint(*retroactive_range)

        # Moderate specificity (can research and memorize)
        specificity_range = cfg.get('specificity', [0.4, 0.7])
        specificity = self.rng.uniform(*specificity_range)

        # No authentic failure stories
        anti_patterns_range = cfg.get('anti_patterns', [0.0, 0.2])
        anti_patterns = self.rng.uniform(*anti_patterns_range)

        # Decent alignment (studied the domain)
        semantic_range = cfg.get('semantic_alignment', [0.5, 0.75])
        semantic_alignment = self.rng.uniform(*semantic_range)

        # MINIMAL or NO web presence
        github_range = cfg.get('github_activity', [0.0, 0.2])
        github_activity = self.rng.uniform(*github_range)

        stackoverflow_range = cfg.get('stackoverflow', [0.0, 0.15])
        stackoverflow = self.rng.uniform(*stackoverflow_range)

        originality_range = cfg.get('content_originality', [0.1, 0.4])
        content_originality = self.rng.uniform(*originality_range)

        # VERY recent profile overhaul
        days_range = cfg.get('days_since_update', [1, 30])
        days_since_update = self.rng.randint(*days_range)

        # Variable (human typing, but may use some LLM)
        response_range = cfg.get('response_variance', [8, 25])
        response_variance = self.rng.uniform(*response_range)

        # SHORT skill duration (recently added)
        duration_range = cfg.get('skill_duration', [15, 120])
        skill_duration = self.rng.randint(*duration_range)

        return CandidateProfile(
            skill_addition_velocity=skill_velocity,
            buzzword_density_delta=buzzword_delta,
            retroactive_edits_count=retroactive_edits,
            specificity_score=specificity,
            anti_pattern_presence=anti_patterns,
            semantic_alignment_score=semantic_alignment,
            github_activity_score=github_activity,
            stackoverflow_contributions=stackoverflow,
            content_originality_ratio=content_originality,
            days_since_profile_update=days_since_update,
            response_time_variance=response_variance,
            skill_claim_duration=skill_duration,
            is_fraud=True,
            fraud_type="profile_fabrication"
        )

    def generate_hybrid_fraud(self) -> CandidateProfile:
        """Generate a hybrid: fabricated profile + LLM answers."""
        cfg = self.config.get('data_generator.hybrid', {})

        # Combines the worst of both
        skill_velocity_range = cfg.get('skill_velocity', [6.0, 12.0])
        skill_velocity = self.rng.uniform(*skill_velocity_range)

        buzzword_delta_range = cfg.get('buzzword_delta', [0.5, 0.9])
        buzzword_delta = self.rng.uniform(*buzzword_delta_range)

        retroactive_range = cfg.get('retroactive_edits', [4, 10])
        retroactive_edits = self.rng.randint(*retroactive_range)

        # Very low specificity + no anti-patterns
        specificity_range = cfg.get('specificity', [0.15, 0.4])
        specificity = self.rng.uniform(*specificity_range)

        anti_patterns_range = cfg.get('anti_patterns', [0.0, 0.15])
        anti_patterns = self.rng.uniform(*anti_patterns_range)

        semantic_range = cfg.get('semantic_alignment', [0.35, 0.65])
        semantic_alignment = self.rng.uniform(*semantic_range)

        # Minimal web presence
        github_range = cfg.get('github_activity', [0.0, 0.15])
        github_activity = self.rng.uniform(*github_range)

        stackoverflow_range = cfg.get('stackoverflow', [0.0, 0.1])
        stackoverflow = self.rng.uniform(*stackoverflow_range)

        originality_range = cfg.get('content_originality', [0.05, 0.3])
        content_originality = self.rng.uniform(*originality_range)

        # Recent updates
        days_range = cfg.get('days_since_update', [1, 45])
        days_since_update = self.rng.randint(*days_range)

        # Low variance (LLM assisted)
        response_range = cfg.get('response_variance', [3, 12])
        response_variance = self.rng.uniform(*response_range)

        # Short duration
        duration_range = cfg.get('skill_duration', [20, 100])
        skill_duration = self.rng.randint(*duration_range)

        return CandidateProfile(
            skill_addition_velocity=skill_velocity,
            buzzword_density_delta=buzzword_delta,
            retroactive_edits_count=retroactive_edits,
            specificity_score=specificity,
            anti_pattern_presence=anti_patterns,
            semantic_alignment_score=semantic_alignment,
            github_activity_score=github_activity,
            stackoverflow_contributions=stackoverflow,
            content_originality_ratio=content_originality,
            days_since_profile_update=days_since_update,
            response_time_variance=response_variance,
            skill_claim_duration=skill_duration,
            is_fraud=True,
            fraud_type="hybrid"
        )

    def generate_dataset(self, n_samples: int, fraud_rate: Optional[float] = None) -> List[CandidateProfile]:
        """
        Generate a balanced dataset of candidates.

        Args:
            n_samples: Total number of candidates to generate
            fraud_rate: Proportion of fraudulent candidates

        Returns:
            List of CandidateProfile objects
        """
        if fraud_rate is None:
            fraud_rate = self.config.env_fraud_rate

        n_fraud = int(n_samples * fraud_rate)
        n_genuine = n_samples - n_fraud

        # Distribute fraud types from config
        fraud_dist = self.config.get('data_generator.fraud_distribution', {})
        llm_ratio = fraud_dist.get('llm_assisted', 0.4)
        profile_ratio = fraud_dist.get('profile_fabrication', 0.35)
        hybrid_ratio = fraud_dist.get('hybrid', 0.25)

        # Distribute fraud types
        n_llm = int(n_fraud * llm_ratio)
        n_profile = int(n_fraud * profile_ratio)
        n_hybrid = n_fraud - n_llm - n_profile

        profiles = []

        # Generate genuine candidates
        for _ in range(n_genuine):
            profiles.append(self.generate_genuine_candidate())

        # Generate fraudulent candidates
        for _ in range(n_llm):
            profiles.append(self.generate_llm_assisted_fraud())

        for _ in range(n_profile):
            profiles.append(self.generate_profile_fabrication_fraud())

        for _ in range(n_hybrid):
            profiles.append(self.generate_hybrid_fraud())

        # Shuffle
        self.rng.shuffle(profiles)

        return profiles

    def profile_to_vector(self, profile: CandidateProfile) -> np.ndarray:
        """Convert profile to feature vector for ML models."""
        return np.array([
            profile.skill_addition_velocity,
            profile.buzzword_density_delta,
            profile.retroactive_edits_count,
            profile.specificity_score,
            profile.anti_pattern_presence,
            profile.semantic_alignment_score,
            profile.github_activity_score,
            profile.stackoverflow_contributions,
            profile.content_originality_ratio,
            profile.days_since_profile_update,
            profile.response_time_variance,
            profile.skill_claim_duration,
        ], dtype=np.float32)


if __name__ == "__main__":
    # Demo
    from config_loader import load_config
    config = load_config()

    generator = CandidateDataGenerator()

    print("=" * 60)
    print("GENUINE CANDIDATE EXAMPLE:")
    print("=" * 60)
    genuine = generator.generate_genuine_candidate()
    print(f"Skill Velocity: {genuine.skill_addition_velocity:.2f}")
    print(f"Specificity Score: {genuine.specificity_score:.2f}")
    print(f"Anti-Pattern Presence: {genuine.anti_pattern_presence:.2f}")
    print(f"GitHub Activity: {genuine.github_activity_score:.2f}")
    print(f"Response Variance: {genuine.response_time_variance:.1f}s")
    print(f"Label: {genuine.fraud_type}\n")

    print("=" * 60)
    print("LLM-ASSISTED FRAUD EXAMPLE:")
    print("=" * 60)
    llm_fraud = generator.generate_llm_assisted_fraud()
    print(f"Skill Velocity: {llm_fraud.skill_addition_velocity:.2f}")
    print(f"Specificity Score: {llm_fraud.specificity_score:.2f}  LOW")
    print(f"Anti-Pattern Presence: {llm_fraud.anti_pattern_presence:.2f}  LOW")
    print(f"Response Variance: {llm_fraud.response_time_variance:.1f}s  LOW")
    print(f"Label: {llm_fraud.fraud_type}\n")

    print("=" * 60)
    print("PROFILE FABRICATION FRAUD EXAMPLE:")
    print("=" * 60)
    profile_fraud = generator.generate_profile_fabrication_fraud()
    print(f"Skill Velocity: {profile_fraud.skill_addition_velocity:.2f}  HIGH")
    print(f"Retroactive Edits: {profile_fraud.retroactive_edits_count}  HIGH")
    print(f"GitHub Activity: {profile_fraud.github_activity_score:.2f}  LOW")
    print(f"Days Since Update: {profile_fraud.days_since_profile_update}  RECENT")
    print(f"Skill Duration: {profile_fraud.skill_claim_duration} days  SHORT")
    print(f"Label: {profile_fraud.fraud_type}\n")

    # Generate dataset
    print("=" * 60)
    print("GENERATING DATASET...")
    print("=" * 60)
    dataset = generator.generate_dataset(n_samples=1000, fraud_rate=0.3)
    fraud_count = sum(1 for p in dataset if p.is_fraud)
    print(f"Total samples: {len(dataset)}")
    print(f"Fraudulent: {fraud_count} ({fraud_count/len(dataset)*100:.1f}%)")
    print(f"Genuine: {len(dataset) - fraud_count} ({(len(dataset)-fraud_count)/len(dataset)*100:.1f}%)")
