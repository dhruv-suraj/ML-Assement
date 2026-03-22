"""
Configuration loader for the Expert Fraud Detection project.
Loads and validates configuration from YAML file.
"""
import yaml
import os
from typing import Any, Dict, List, Optional
from pathlib import Path


class Config:
    """Configuration manager that loads and provides access to all config values."""

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration from YAML file.

        Args:
            config_path: Path to config file. If None, looks for config.yaml in current directory.
        """
        if config_path is None:
            # Look for config.yaml in the same directory as this file
            config_path = Path(__file__).parent / 'config.yaml'

        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_path, 'r') as f:
            self._config = yaml.safe_load(f)

    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Get configuration value using dot-notation path.

        Args:
            key_path: Dot-separated path to config value (e.g., 'agent.learning.learning_rate')
            default: Default value if key not found

        Returns:
            Configuration value

        Example:
            config.get('agent.learning.learning_rate')  # Returns 0.0005
        """
        keys = key_path.split('.')
        value = self._config

        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default

        return value

    def get_section(self, section: str) -> Dict:
        """
        Get entire configuration section.

        Args:
            section: Section name (e.g., 'agent', 'environment')

        Returns:
            Dictionary containing section configuration
        """
        return self._config.get(section, {})

    @property
    def random_seed(self) -> int:
        """Get random seed."""
        return self.get('random_seed', 42)

    # Environment properties
    @property
    def env_dataset_size(self) -> int:
        return self.get('environment.dataset_size', 1000)

    @property
    def env_fraud_rate(self) -> float:
        return self.get('environment.fraud_rate', 0.3)

    # Agent properties
    @property
    def agent_hidden_dims(self) -> List[int]:
        return self.get('agent.network.hidden_dims', [128, 128, 64])

    @property
    def agent_learning_rate(self) -> float:
        return self.get('agent.learning.learning_rate', 5e-4)

    @property
    def agent_gamma(self) -> float:
        return self.get('agent.learning.gamma', 0.99)

    @property
    def agent_epsilon_start(self) -> float:
        return self.get('agent.exploration.epsilon_start', 1.0)

    @property
    def agent_epsilon_end(self) -> float:
        return self.get('agent.exploration.epsilon_end', 0.01)

    @property
    def agent_epsilon_decay(self) -> float:
        return self.get('agent.exploration.epsilon_decay', 0.997)

    @property
    def agent_buffer_capacity(self) -> int:
        return self.get('agent.replay_buffer.capacity', 20000)

    @property
    def agent_batch_size(self) -> int:
        return self.get('agent.replay_buffer.batch_size', 128)

    @property
    def agent_target_update_freq(self) -> int:
        return self.get('agent.training.target_update_freq', 5)

    # Training properties
    @property
    def training_num_episodes(self) -> int:
        return self.get('training.num_episodes', 3000)

    @property
    def training_eval_interval(self) -> int:
        return self.get('training.eval_interval', 50)

    @property
    def training_warmup_episodes(self) -> int:
        return self.get('training.warmup_episodes', 200)

    @property
    def model_save_path(self) -> str:
        save_dir = self.get('training.model.save_dir', 'models')
        filename = self.get('training.model.save_filename', 'improved_dqn_agent.pt')
        return os.path.join(save_dir, filename)

    def to_dict(self) -> Dict:
        """Return full configuration as dictionary."""
        return self._config.copy()

    def __repr__(self) -> str:
        return f"Config(random_seed={self.random_seed})"


# Global configuration instance
_global_config: Optional[Config] = None


def load_config(config_path: Optional[str] = None) -> Config:
    """
    Load configuration from file and set as global config.

    Args:
        config_path: Path to config file. If None, uses default location.

    Returns:
        Config instance
    """
    global _global_config
    _global_config = Config(config_path)
    return _global_config


def get_config() -> Config:
    """
    Get global configuration instance.

    Returns:
        Config instance

    Raises:
        RuntimeError: If config hasn't been loaded yet
    """
    global _global_config
    if _global_config is None:
        # Auto-load default config
        _global_config = Config()
    return _global_config


if __name__ == "__main__":
    # Demo the config loader
    print("=" * 60)
    print("CONFIG LOADER DEMO")
    print("=" * 60)

    config = load_config()

    print(f"\nRandom seed: {config.random_seed}")
    print(f"\nEnvironment dataset size: {config.env_dataset_size}")
    print(f"Environment fraud rate: {config.env_fraud_rate}")

    print(f"\nAgent hidden dims: {config.agent_hidden_dims}")
    print(f"Agent learning rate: {config.agent_learning_rate}")
    print(f"Agent gamma: {config.agent_gamma}")

    print(f"\nTraining episodes: {config.training_num_episodes}")
    print(f"Model save path: {config.model_save_path}")

    print(f"\nReward for correct flag: {config.get('environment.rewards.correct_flag')}")
    print(f"Reward for false flag: {config.get('environment.rewards.false_flag')}")

    print(f"\nGenuine candidate skill velocity range: {config.get('data_generator.genuine.skill_velocity')}")
    print(f"LLM-assisted specificity range: {config.get('data_generator.llm_assisted.specificity')}")

    print("\n" + "=" * 60)
    print("All configuration loaded successfully!")
    print("=" * 60)
