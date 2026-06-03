"""Part 2: contextual bandit over synthesis prompt strategies.

Five prompt strategies ("arms"). Epsilon-greedy selection with online
incremental-mean Q-value updates. A rolling-window improvement curve is
returned for plotting.
"""

from __future__ import annotations

import random
from datetime import datetime, timezone
from typing import Dict, List, Optional


PROMPT_STRATEGIES: Dict[str, str] = {
    "baseline": "Standard synthesis prompt (Prompt 5 version)",
    "verbose_context": "Include full nursing notes verbatim as additional context",
    "structured_format": "Force numbered list format for all sections",
    "with_correction_memory": "Prepend 3 most recent (draft, edit) pairs as few-shot examples",
    "doctor_style": "Include doctor's edited examples as style reference in system prompt",
}


class ContextualBanditLearner:
    """Epsilon-greedy multi-armed bandit over synthesis prompt strategies.

    Uses a private ``random.Random`` instance for reproducibility -- two
    bandits with the same ``seed`` always produce the same selection
    sequence regardless of the global random state. This matters for
    tests, where the global random state may have been advanced by
    earlier tests.
    """

    def __init__(
        self,
        strategies: Optional[Dict[str, str]] = None,
        epsilon: float = 0.15,
        seed: Optional[int] = None,
    ) -> None:
        self.strategies: Dict[str, str] = (
            dict(strategies) if strategies is not None else dict(PROMPT_STRATEGIES)
        )
        self.epsilon: float = epsilon
        self.q_values: Dict[str, float] = {k: 0.5 for k in self.strategies}
        self.n_pulls: Dict[str, int] = {k: 0 for k in self.strategies}
        self.history: List[Dict[str, object]] = []
        self._rng: random.Random = random.Random(seed)

    def select_strategy(self) -> str:
        if self._rng.random() < self.epsilon:
            return self._rng.choice(list(self.strategies.keys()))
        return max(self.q_values, key=self.q_values.get)

    def update(self, strategy: str, reward: float) -> None:
        if strategy not in self.q_values:
            raise KeyError(f"Unknown strategy: {strategy}")
        self.n_pulls[strategy] += 1
        n = self.n_pulls[strategy]
        self.q_values[strategy] += (reward - self.q_values[strategy]) / n
        self.history.append(
            {
                "strategy": strategy,
                "reward": reward,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )

    def get_improvement_curve(self, window: int = 5) -> Dict[str, object]:
        rewards: List[float] = [float(h["reward"]) for h in self.history]
        rolling: List[float] = []
        for i in range(len(rewards)):
            lo = max(0, i - window + 1)
            rolling.append(sum(rewards[lo : i + 1]) / max(1, i - lo + 1))
        return {
            "iterations": list(range(len(rewards))),
            "rolling_avg_reward": rolling,
            "per_iteration_reward": rewards,
            "final_q_values": dict(self.q_values),
            "n_pulls": dict(self.n_pulls),
            "best_strategy": max(self.q_values, key=self.q_values.get),
        }
