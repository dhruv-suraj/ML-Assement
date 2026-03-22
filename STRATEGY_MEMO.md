<!-- Fraud Detection Strategy -->

The problem is people using ChatGPT to fake expertise during hiring. Traditional supervised learning doesn't work here because we don't have tons of labeled data, and fraudsters keep evolving their tactics.

<!-- Key Signals -->

I'm focusing on three main categories:

  Temporal signals   - These are the hardest to fake. Stuff like suddenly adding 5+ trendy skills to LinkedIn right before job hunting, or backdating expertise claims. Real experts build skills gradually over time.

 Response quality  - LLMs give themselves away. Their answers are weirdly generic, they never mention specific error messages or version numbers, and they don't talk about mistakes they learned from. Response times are also suspiciously consistent.

 Web signals  - GitHub activity should match resume claims. Stack Overflow contributions should align with LinkedIn. External sources are way harder to fabricate than just editing your profile.

 <!-- Why RL? -->

Instead of yes/no classification, I'm using three actions: FLAG (reject), PASS (accept), and PROBE (request live coding test). This matches how real hiring works.

The reward function reflects actual business costs - falsely rejecting a good candidate (-15 points) hurts more than accidentally hiring a fraud (-8 points) because talent is scarce. Getting it right gives +10 for catching fraud, +5 for passing genuine candidates.

<!--Training Approach -->

Using a DQN with prioritized experience replay. Training on synthetic data with ~30% fraud rate, split between LLM-assisted, profile fabrication, and hybrid cases. Starting with obvious frauds then ramping up difficulty (curriculum learning).

Target is 85-90% accuracy with under 5% false positives. The agent should learn to use PROBE action about 10-15% of the time when uncertain.

The whole system adapts as fraudsters get smarter, which is the main advantage over static rules.
