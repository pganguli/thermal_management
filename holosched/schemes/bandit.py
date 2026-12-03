"""Candidate parameter sets ("arms") and the epsilon-greedy bandit that picks among them."""

import itertools
import random
from typing import List, Optional, Sequence, Tuple

Arm = Tuple[float, ...]


def make_arms(
    anchor: Sequence[float], half_width: Sequence[float], bounds: Sequence[Tuple[float, float]]
) -> List[Arm]:
    """Build the 2**k corner arms around ``anchor``.

    For each of the k parameters, take ``anchor - half_width`` and
    ``anchor + half_width``; every combination is one arm (16 for k = 4).
    Values outside ``bounds`` are clipped back to the nearest edge.
    """
    arms = []
    for sigma in itertools.product((-1.0, 1.0), repeat=len(anchor)):
        arm = []
        for p, d, s, (lo, hi) in zip(anchor, half_width, sigma, bounds):
            arm.append(min(hi, max(lo, p + d * s)))
        arms.append(tuple(arm))
    return arms


class EpsilonGreedy:
    """Epsilon-greedy bandit with a sample-weighted mean reward per arm.

    Each epoch, with probability ``epsilon`` an arm is picked at random
    ("explore"); otherwise the arm with the best mean so far ("exploit").
    Until any arm has a reward, the pick is random.
    """

    def __init__(self, n_arms: int, epsilon: float, rng: random.Random) -> None:
        self.n_arms = n_arms
        self.epsilon = float(epsilon)
        self.rng = rng
        self.reward_sum = [0.0] * n_arms
        self.reward_count = [0] * n_arms

    def mean(self, i: int) -> Optional[float]:
        if self.reward_count[i] == 0:
            return None
        return self.reward_sum[i] / self.reward_count[i]

    def best(self) -> Optional[int]:
        """Index of the arm with the highest mean (ties go to the lower index)."""
        tried = [i for i in range(self.n_arms) if self.reward_count[i] > 0]
        if not tried:
            return None
        return max(tried, key=lambda i: (self.mean(i), -i))

    def select(self) -> Tuple[int, str]:
        """Return ``(arm_index, how)`` where ``how`` says why it was chosen."""
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(self.n_arms), "explore"
        best = self.best()
        if best is None:
            return self.rng.randrange(self.n_arms), "explore(no reward yet)"
        return best, "exploit"

    def update(self, i: int, samples: Sequence[float]) -> None:
        self.reward_sum[i] += float(sum(samples))
        self.reward_count[i] += len(samples)
