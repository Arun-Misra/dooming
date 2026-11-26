"""Evaluation harness: run any `reset()/act(obs)` agent over map specs and tabulate results.

The policy interface matches the submission contract (docs/CONTRACT.md §6), so a
trained `DoomAgent` can be dropped in unchanged in phase 2. The phase-1 default is
a seeded random policy, which gives the baseline table for the project brief.

`privileged_state()` is used here for metrics only. It is never passed to the
agent: this is an evaluation tool, not part of the submission.

Usage:
    uv run python -m training.doomrl.evaluate --maps maps/two_rooms.wad --seeds 0 1 2
    uv run python -m training.doomrl.evaluate --maps maps/two_rooms.wad:MAP01 --json out.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from doom_env import make_env

COVERAGE_CELL = 64.0  # map units, only used for the "unique cells" metric


@dataclass(frozen=True)
class MapSpec:
    wad: str
    map_name: str = "MAP01"
    ticks: int = 2100

    @property
    def label(self) -> str:
        return f"{Path(self.wad).name}:{self.map_name}"

    @staticmethod
    def parse(text: str, ticks: int) -> "MapSpec":
        wad, _, map_name = text.partition(":")
        return MapSpec(wad=wad, map_name=(map_name or "MAP01").upper(), ticks=ticks)


@dataclass
class EpisodeResult:
    map: str
    seed: int
    outcome: str
    steps: int
    total_reward: float
    kills: int
    damage_taken: float
    keys: int
    cells_visited: int
    min_health: float


class RandomAgent:
    """Seeded random policy: the phase-1 baseline."""

    def __init__(self, action_space, seed: int = 0):
        self.action_space = action_space
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def act(self, observation) -> np.ndarray:
        return self.rng.integers(0, 2, size=self.action_space.shape, dtype=np.int8)


def run_episode(env, agent, seed: int, label: str) -> EpisodeResult:
    obs, _ = env.reset(seed=seed)
    agent.reset()
    visited: set[tuple[int, int]] = set()
    total, steps, min_health = 0.0, 0, float("inf")

    while True:
        obs, reward, terminated, truncated, _ = env.step(agent.act(obs))
        total += float(reward)
        steps += 1
        state = env.privileged_state()
        visited.add((int(state["x"] // COVERAGE_CELL), int(state["y"] // COVERAGE_CELL)))
        min_health = min(min_health, state["health"])
        if terminated or truncated:
            break

    outcome = "exit" if state["exit_reached"] else ("died" if state["dead"] else "tick cap")
    return EpisodeResult(
        map=label,
        seed=seed,
        outcome=outcome,
        steps=steps,
        total_reward=total,
        kills=state["kills"],
        damage_taken=state["damage_taken"],
        keys=int(np.sum(state["keys"])),
        cells_visited=len(visited),
        min_health=min_health,
    )


def evaluate(specs: list[MapSpec], seeds: list[int], agent_factory=RandomAgent) -> list[EpisodeResult]:
    results: list[EpisodeResult] = []
    for spec in specs:
        env = make_env(spec.wad, spec.map_name, episode_ticks=spec.ticks)
        try:
            for seed in seeds:
                results.append(run_episode(env, agent_factory(env.action_space, seed), seed, spec.label))
        finally:
            env.close()
    return results


def summarize(results: list[EpisodeResult]) -> str:
    """Markdown table, one row per map plus an overall row."""
    by_map: dict[str, list[EpisodeResult]] = {}
    for row in results:
        by_map.setdefault(row.map, []).append(row)

    def line(name: str, rows: list[EpisodeResult]) -> str:
        n = len(rows)
        return (
            f"| {name} | {n} | {100 * sum(r.outcome == 'exit' for r in rows) / n:.0f}% "
            f"| {np.mean([r.total_reward for r in rows]):.2f} "
            f"| {np.mean([r.kills for r in rows]):.1f} "
            f"| {np.mean([r.damage_taken for r in rows]):.0f} "
            f"| {np.mean([r.keys for r in rows]):.1f} "
            f"| {np.mean([r.steps for r in rows]):.0f} "
            f"| {np.mean([r.cells_visited for r in rows]):.0f} |"
        )

    header = (
        "| Map | Episodes | Exit | Return | Kills | Damage | Keys | Steps | Cells |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    rows = [header]
    for name, group in by_map.items():
        rows.append(line(name, group))
    if len(by_map) > 1:
        rows.append(line("**all**", results))
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", nargs="+", default=["maps/two_rooms.wad"],
                        help="WAD or WAD:MAP entries (default: the test map)")
    parser.add_argument("--ticks", type=int, default=2100, help="episode tick cap")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2], help="reset seeds")
    parser.add_argument("--json", help="write per-episode results to this file")
    args = parser.parse_args(argv)

    specs = [MapSpec.parse(text, args.ticks) for text in args.maps]
    results = evaluate(specs, args.seeds)
    print(summarize(results))
    if args.json:
        Path(args.json).write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
