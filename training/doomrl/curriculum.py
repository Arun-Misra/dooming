"""Curriculum ladder with replay mixing across the 5 DOOM tiers.

Progression order: ``warmup -> combat -> exploration -> progression -> gauntlet``.
Promotions are gated on minimum steps in the stage plus rolling exit-rate
(and optional return) criteria, while reserving a configurable ``replay_mix_prob``
for previously unlocked stages to prevent catastrophic forgetting.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from training.mapgen.layout import TIERS

STAGES: tuple[str, ...] = tuple(TIERS)


@dataclass(frozen=True, slots=True)
class StageGate:
    """Promotion criteria out of a curriculum stage."""

    stage: str
    min_steps: int = 20_000
    max_steps: int | None = None
    target_exit_rate: float = 0.60
    target_mean_return: float | None = None


def default_stage_gates() -> tuple[StageGate, ...]:
    return (
        StageGate("warmup", min_steps=8_000, max_steps=60_000, target_exit_rate=0.70),
        StageGate("combat", min_steps=20_000, max_steps=120_000, target_exit_rate=0.55),
        StageGate("exploration", min_steps=30_000, max_steps=180_000, target_exit_rate=0.50),
        StageGate("progression", min_steps=40_000, max_steps=240_000, target_exit_rate=0.45),
        StageGate("gauntlet", min_steps=0, max_steps=None, target_exit_rate=1.0),
    )


def scaled_stage_gates(total_steps: int, num_envs: int = 1) -> tuple[StageGate, ...]:
    """Scale forced-promotion caps to the run budget and worker count.

    The caps are a safety valve, not a schedule: a stage that meets its exit-rate
    gate promotes earlier. ``max_steps`` counts *total* environment steps, so a
    20-env run burns a fixed fraction in 1/20 of the per-env time. The per-env
    floor guarantees at least one full episode per worker before a stage can be
    force-promoted; without it warmup was skipped with zero completed episodes.
    """
    total = max(1, int(total_steps))
    envs = max(1, int(num_envs))
    fractions = {
        "warmup": 0.02,
        "combat": 0.03,
        "exploration": 0.05,
        "progression": 0.20,
    }
    per_env_floor = {
        "warmup": 600,
        "combat": 600,
        "exploration": 600,
        "progression": 1_200,
    }
    gates: list[StageGate] = []
    for gate in default_stage_gates():
        if gate.stage in fractions:
            cap = max(
                1_000,
                int(total * fractions[gate.stage]),
                per_env_floor[gate.stage] * envs,
            )
            gate = StageGate(
                stage=gate.stage,
                min_steps=gate.min_steps,
                max_steps=cap,
                target_exit_rate=gate.target_exit_rate,
                target_mean_return=gate.target_mean_return,
            )
        gates.append(gate)
    return tuple(gates)


@dataclass(slots=True)
class CurriculumConfig:
    """Settings for the staged curriculum ladder and replay mixing."""

    stages: tuple[str, ...] = STAGES
    gates: tuple[StageGate, ...] = field(default_factory=default_stage_gates)
    replay_mix_prob: float = 0.25
    eval_window: int = 40
    min_episodes_to_promote: int = 16


class CurriculumManager:
    """Manages stage progression, replay mixing, and worker tier assignments."""

    def __init__(self, config: CurriculumConfig | None = None, *, start_stage: int = 0) -> None:
        self.config = config or CurriculumConfig()
        if not self.config.stages:
            raise ValueError("stages must be non-empty")
        for s in self.config.stages:
            if s not in TIERS:
                raise ValueError(f"Unknown curriculum stage {s!r}; expected one of {TIERS}")
        if not 0.0 <= self.config.replay_mix_prob <= 1.0:
            raise ValueError("replay_mix_prob must lie in [0, 1]")

        self._gates_by_stage = {g.stage: g for g in self.config.gates}
        self.stage_idx = max(0, min(len(self.config.stages) - 1, int(start_stage)))
        self.stage_steps = 0
        self.total_steps = 0
        self.promotions = 0
        self._recent_exits: deque[int] = deque(maxlen=self.config.eval_window)
        self._recent_returns: deque[float] = deque(maxlen=self.config.eval_window)

    @property
    def current_stage(self) -> str:
        return self.config.stages[self.stage_idx]

    @property
    def unlocked_stages(self) -> tuple[str, ...]:
        return self.config.stages[: self.stage_idx + 1]

    @property
    def rolling_exit_rate(self) -> float:
        if not self._recent_exits:
            return 0.0
        return float(sum(self._recent_exits) / len(self._recent_exits))

    @property
    def rolling_mean_return(self) -> float:
        if not self._recent_returns:
            return 0.0
        return float(sum(self._recent_returns) / len(self._recent_returns))

    def tier_distribution(self) -> dict[str, float]:
        """Return sampling probabilities across unlocked stages (including replay mixing)."""
        cur = self.current_stage
        if self.stage_idx == 0 or self.config.replay_mix_prob <= 0.0:
            return {cur: 1.0}
        earlier = self.config.stages[: self.stage_idx]
        replay_each = self.config.replay_mix_prob / len(earlier)
        dist = {stage: replay_each for stage in earlier}
        dist[cur] = 1.0 - self.config.replay_mix_prob
        return dist

    def sample_tier(self, rng: np.random.Generator) -> str:
        """Sample a tier according to ``tier_distribution``."""
        dist = self.tier_distribution()
        stages = list(dist.keys())
        probs = np.asarray([dist[s] for s in stages], dtype=np.float64)
        probs /= probs.sum()
        idx = int(rng.choice(len(stages), p=probs))
        return stages[idx]

    def assign_env_tiers(self, num_envs: int) -> list[str]:
        """Deterministically allocate worker env slots across current + replay tiers."""
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")
        if self.stage_idx == 0 or num_envs == 1 or self.config.replay_mix_prob <= 0.0:
            return [self.current_stage] * num_envs

        n_replay = min(num_envs - 1, max(1, round(num_envs * self.config.replay_mix_prob)))
        n_current = num_envs - n_replay
        earlier = self.config.stages[: self.stage_idx]
        assigned = [self.current_stage] * n_current
        for idx in range(n_replay):
            assigned.append(earlier[idx % len(earlier)])
        return assigned

    def _should_promote(self) -> bool:
        if self.stage_idx >= len(self.config.stages) - 1:
            return False
        gate = self._gates_by_stage.get(self.current_stage, StageGate(self.current_stage))
        if gate.max_steps is not None and self.stage_steps >= gate.max_steps:
            return True
        if self.stage_steps < gate.min_steps:
            return False
        if len(self._recent_exits) < self.config.min_episodes_to_promote:
            return False
        if self.rolling_exit_rate < gate.target_exit_rate:
            return False
        if gate.target_mean_return is not None and self.rolling_mean_return < gate.target_mean_return:
            return False
        return True

    def record(
        self,
        *,
        steps_delta: int,
        episode_returns: Sequence[float],
        exits: int,
    ) -> bool:
        """Record rollout progress; returns True if curriculum advanced to the next stage."""
        self.stage_steps += int(steps_delta)
        self.total_steps += int(steps_delta)

        n_eps = len(episode_returns)
        if n_eps > 0:
            clamped_exits = max(0, min(n_eps, int(exits)))
            flags = [1] * clamped_exits + [0] * (n_eps - clamped_exits)
            for flag, ret in zip(flags, episode_returns, strict=True):
                self._recent_exits.append(flag)
                self._recent_returns.append(float(ret))

        if self._should_promote():
            self.stage_idx += 1
            self.stage_steps = 0
            self.promotions += 1
            self._recent_exits.clear()
            self._recent_returns.clear()
            return True
        return False

    def state_dict(self) -> dict[str, Any]:
        return {
            "stage_idx": self.stage_idx,
            "stage_steps": self.stage_steps,
            "total_steps": self.total_steps,
            "promotions": self.promotions,
            "recent_exits": list(self._recent_exits),
            "recent_returns": list(self._recent_returns),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.stage_idx = max(0, min(len(self.config.stages) - 1, int(state["stage_idx"])))
        self.stage_steps = int(state["stage_steps"])
        self.total_steps = int(state["total_steps"])
        self.promotions = int(state.get("promotions", 0))
        self._recent_exits = deque(state.get("recent_exits", ()), maxlen=self.config.eval_window)
        self._recent_returns = deque(state.get("recent_returns", ()), maxlen=self.config.eval_window)
