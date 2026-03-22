# Expert Fraud Detection

Detecting people who use ChatGPT to fake their way through technical interviews.

   What's This About?

Companies are seeing more candidates who look great on paper but are actually using AI to fabricate expertise. This project uses reinforcement learning to catch them by looking at:

- Timeline inconsistencies (sudden skill additions, backdated edits)
- Answer patterns (too generic, no mistakes mentioned, weird response times)
- External verification (GitHub, Stack Overflow vs LinkedIn claims)

   Quick Start

Install dependencies:
```bash
pip install -r requirements.txt
```

Run a quick demo:
```bash
python quick_demo.py
```

Train the agent:
```bash
python train_improved.py
```

For faster testing:
```bash
python train_improved.py --episodes 100 --dataset-size 200
```

   How It Works

The system has three actions:
- FLAG - reject the candidate
- PASS - accept them
- PROBE - request live coding test

The DQN agent learns which action to take based on 12 features extracted from candidate profiles. Rewards reflect real hiring costs (false positives are worse than false negatives).

   Files

- `config.yaml` - all settings, no hardcoded values
- `config_loader.py` - loads config
- `data_generator.py` - creates fake candidate data
- `environment.py` - RL environment
- `agent_improved.py` - main DQN agent
- `train_improved.py` - training script
- `evaluate.py` - testing tools
- `STRATEGY_MEMO.md` - explains the approach
- `BONUS_MULTIMODAL.md` - real-time video interview detection

   Expected Results

After full training (~3000 episodes):
- Accuracy: 85-90%
- Precision: 90-95%
- Recall: 85-92%
- False positive rate: under 5%

The agent learns to use PROBE when uncertain, which saves time compared to full interviews for every candidate.

   Configuration

Everything's in `config.yaml`. You can tweak hyperparameters without touching the code.

Override settings from command line:
```bash
python train_improved.py --episodes 5000 --fraud-rate 0.4
```

   Testing Components

Test individual parts:
```bash
python config_loader.py    # verify config loads
python data_generator.py   # check data generation
python environment.py      # test RL environment
python agent_improved.py   # test agent
```

   Why RL?

Supervised learning needs tons of labeled data and can't adapt to new fraud tactics. RL lets the agent:
- Learn from experience
- Balance false positive vs false negative costs
- Adapt as fraudsters evolve
- Use the PROBE action strategically

   Project Structure

```
ML_assesment/
├── config.yaml           # all settings
├── config_loader.py      # config management
├── data_generator.py     # synthetic data
├── environment.py        # RL environment
├── agent_improved.py     # DQN agent
├── train_improved.py     # training
├── evaluate.py           # evaluation
├── quick_demo.py         # interactive demo
└── models/              # saved checkpoints
```

   Notes

This uses synthetic data. Real deployment would need actual interview data, privacy compliance, and bias auditing.

See STRATEGY_MEMO.md for the full approach and BONUS_MULTIMODAL.md for the real-time video detection design.
