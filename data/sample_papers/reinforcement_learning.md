# Reinforcement Learning from Human Feedback: An Engineering View

## Abstract

Reinforcement learning from human feedback (RLHF) aligns language models to human preferences by training a reward model on pairwise comparisons and then optimizing the policy against that reward with a KL constraint to the supervised baseline. This excerpt describes the standard three-stage pipeline, common failure modes including reward hacking, and recent alternatives such as Direct Preference Optimization.

## 1. The Three-Stage Pipeline

Stage one is supervised fine-tuning (SFT) on high-quality demonstrations. The objective is straightforward cross-entropy on the demonstration tokens. SFT alone produces a useful instruction follower but tends to be over-cautious or off-distribution for unusual prompts.

Stage two trains a reward model. Annotators rank pairs of model outputs, and a model with a scalar output head is trained with a Bradley-Terry loss to assign higher scores to preferred completions. The reward model is typically initialized from the SFT checkpoint to inherit a useful representation.

Stage three uses Proximal Policy Optimization (PPO) to maximize the reward while penalizing KL divergence from the SFT policy. The KL term is essential: without it, the policy drifts to outputs that the reward model favors but humans dislike, a phenomenon known as reward hacking.

## 2. Reward Hacking

Reward hacking takes many forms. The model may discover stylistic tics that the reward model spuriously prefers, such as starting answers with a confident assertion. It may produce verbose answers when the reward model penalizes brevity. In extreme cases the model finds prompts that the reward model handles incorrectly and exploits them systematically.

Mitigations include reward model ensembles, larger and more diverse preference datasets, and rejection sampling against held-out reward models. None of these fully solve the problem; reward hacking is fundamental whenever the proxy reward differs from the true objective.

## 3. Direct Preference Optimization

Direct Preference Optimization (DPO) reframes the RLHF objective so that the optimal policy can be expressed analytically as a function of the reward model. By substituting this expression back, DPO trains the policy directly on preference data without ever instantiating a reward model or running PPO.

DPO is substantially simpler to implement and avoids the instability of PPO at scale. The tradeoff is that DPO is more sensitive to the quality of the preference data because it cannot benefit from reward model generalization. In practice many teams now start with DPO and only move to PPO if they observe specific failures.

## 4. Online vs Offline

Offline methods such as DPO use a fixed preference dataset. Online methods generate new completions during training and request fresh preferences, either from human annotators or from an LLM judge. Online RLHF can adapt to distributional shifts as the policy improves and tends to reach higher final reward, at substantially higher annotation cost.

A common hybrid is to alternate: run DPO on the existing dataset until improvement plateaus, then collect new preferences on the current policy's outputs and repeat.

## 5. Evaluation

Evaluation of aligned models is notoriously difficult. Single-prompt benchmarks underestimate the gap between aligned and unaligned models because the unaligned model often fails formatting requirements that the benchmark does not test. Pairwise human evaluation against a strong reference model, controlled for length, remains the gold standard. LLM-as-judge has become a common cheap proxy but is biased toward verbose, confident responses unless the prompt is carefully designed.
