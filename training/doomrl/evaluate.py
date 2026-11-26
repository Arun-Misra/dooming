"""Per-tier evaluation harness with variant (ablation) comparison.

Runs any `reset()/act(obs)` agent over per-tier map suites and reports metrics
grouped by tier and by variant, as a markdown table and optional JSON.

Policies are contract-shaped (`submission.agent.DoomAgent` drops in unchanged), so
this tool is also what phase-3 ablation runs use: pass several `--variant` entries
and compare them on the same seeds and maps.

`privileged_state()` is used for metrics only. It is never passed to the agent.

Usage:
    # random baseline over one generated map per tier
    uv run python -m training.doomrl.evaluate

    # ablation: random vs an exported policy
    uv run python -m training.doomrl.evaluate \
        --variant random --variant init=agent:submission/weights \
        --report training/reports/phase3.md

    # custom maps
    uv run python -m training.doomrl.evaluate --suite custom --maps maps/two_rooms.wad
"""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from doom_env import make_env
from training.doomrl.reward import RewardConfig, ShapedDoomEnv
from training.mapgen import TIERS as MAP_TIERS
from training.mapgen import generate_layout, write_wad
from training.mapgen.batch import EVAL_SEED_BASE, HELD_OUT_SEEDS

COVERAGE_CELL = 64.0  # map units, only used for the "unique cells" metric
DEFAULT_TIERS = ("combat", "exploration", "progression", "gauntlet")


@dataclass(frozen=True)
class MapSpec:
    wad: str
    map_name: str = "MAP01"
    ticks: int = 2100
    tier: str = "custom"

    @property
    def label(self) -> str:
        return f"{Path(self.wad).name}:{self.map_name}"

    @staticmethod
    def parse(text: str, ticks: int, tier: str = "custom") -> "MapSpec":
        wad, _, map_name = text.partition(":")
        return MapSpec(wad=wad, map_name=(map_name or "MAP01").upper(), ticks=ticks, tier=tier)


@dataclass
class EpisodeResult:
    variant: str
    tier: str
    map: str
    seed: int
    outcome: str
    steps: int
    total_reward: float
    shaped_return: float
    exit_share: float
    kills: int
    damage_taken: float
    keys: int
    cells_visited: int
    min_health: float


class RandomAgent:
    """Seeded random policy: baseline and null variant."""

    def __init__(self, action_space, seed: int = 0):
        self.action_space = action_space
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def reseed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, observation) -> np.ndarray:
        return self.rng.integers(0, 2, size=self.action_space.shape, dtype=np.int8)


# --------------------------------------------------------------------- variants
def variant_factory(spec: str, device: str = "cpu"):
    """`random` or `agent:WEIGHTS_DIR` -> factory(observation_space, action_space, seed)."""
    if spec == "random":
        return lambda obs_space, act_space, seed: RandomAgent(act_space, seed)
    if spec.startswith("agent:"):
        weights_dir = spec.split(":", 1)[1]

        def factory(obs_space, act_space, seed):
            import os

            os.environ["DOOM_AGENT_WEIGHTS"] = str(Path(weights_dir) / "policy.pt")
            from submission.agent import DoomAgent

            return DoomAgent(obs_space, act_space, device)

        return factory
    raise ValueError(f"unknown variant spec {spec!r}; use 'random' or 'agent:WEIGHTS_DIR'")


def parse_variant(text: str) -> tuple[str, str]:
    name, sep, spec = text.partition("=")
    if not sep:
        return text, text
    if not name or not spec:
        raise ValueError(f"bad --variant {text!r}; expected NAME=SPEC")
    return name, spec


# ---------------------------------------------------------------------- episodes
def run_episode(env, agent, seed: int, *, stochastic: bool = False, temperature: float = 1.0) -> dict:
    obs, _ = env.reset(seed=seed)
    agent.reset()
    visited: set[tuple[int, int]] = set()
    raw_total, shaped_total, steps, min_health = 0.0, 0.0, 0, float("inf")
    exit_component, total_component = 0.0, 0.0

    while True:
        if stochastic:
            try:
                action = agent.act(obs, stochastic=True, temperature=temperature)
            except TypeError:
                action = agent.act(obs)
        else:
            action = agent.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        raw_total += float(info.get("raw_reward", reward))
        shaped_total += float(reward)
        breakdown = info.get("reward_breakdown") or {}
        exit_component += float(breakdown.get("exit", 0.0))
        total_component += float(breakdown.get("total", 0.0))
        steps += 1
        state = env.privileged_state()
        visited.add((int(state["x"] // COVERAGE_CELL), int(state["y"] // COVERAGE_CELL)))
        min_health = min(min_health, state["health"])
        if terminated or truncated:
            break

    outcome = "exit" if state["exit_reached"] else ("died" if state["dead"] else "tick cap")
    exit_share = (
        min(1.0, exit_component / abs(total_component))
        if abs(total_component) > 1e-6
        else 0.0
    )
    return {
        "outcome": outcome,
        "steps": steps,
        "total_reward": raw_total,
        "shaped_return": shaped_total,
        "exit_share": exit_share,
        "kills": state["kills"],
        "damage_taken": state["damage_taken"],
        "keys": int(np.sum(state["keys"])),
        "cells_visited": len(visited),
        "min_health": min_health,
    }


def evaluate(variant: str, spec: str, specs: list[MapSpec], seeds: list[int],
             device: str = "cpu", *, stochastic: bool = False,
             temperature: float = 1.0) -> list[EpisodeResult]:
    factory = variant_factory(spec, device)
    results: list[EpisodeResult] = []
    for map_spec in specs:
        raw_env = make_env(map_spec.wad, map_spec.map_name, episode_ticks=map_spec.ticks)
        env = ShapedDoomEnv(
            raw_env,
            RewardConfig(),
            max_steps=max(1, map_spec.ticks // 4),
        )
        try:
            # One agent per map: on CUDA this loads weights once instead of per seed.
            agent = factory(env.observation_space, env.action_space, seeds[0] if seeds else 0)
            for seed in seeds:
                reseed = getattr(agent, "reseed", None)
                if reseed is not None:
                    reseed(seed)
                metrics = run_episode(
                    env, agent, seed, stochastic=stochastic, temperature=temperature
                )
                results.append(EpisodeResult(
                    variant=variant,
                    tier=map_spec.tier,
                    map=map_spec.label,
                    seed=seed,
                    **metrics,
                ))
        finally:
            env.close()
    return results


# ---------------------------------------------------------------------- reporting
def _row(name: str, rows: list[EpisodeResult]) -> str:
    n = len(rows)
    return (
        f"| {name} | {n} | {100 * sum(r.outcome == 'exit' for r in rows) / n:.0f}% "
        f"| {100 * np.mean([r.exit_share for r in rows]):.0f}% "
        f"| {np.mean([r.shaped_return for r in rows]):.2f} "
        f"| {np.mean([r.total_reward for r in rows]):.2f} "
        f"| {np.mean([r.kills for r in rows]):.1f} "
        f"| {np.mean([r.damage_taken for r in rows]):.0f} "
        f"| {np.mean([r.keys for r in rows]):.1f} "
        f"| {np.mean([r.steps for r in rows]):.0f} "
        f"| {np.mean([r.cells_visited for r in rows]):.0f} |"
    )


def summarize(results: list[EpisodeResult]) -> str:
    """Markdown table: one row per (variant, tier) plus a per-variant overall row."""
    header = (
        "| Variant | Tier | Episodes | Exit | Exit share | Shaped | Raw | Kills | Damage | Keys | Steps | Cells |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    lines = [header]
    tiers = list(dict.fromkeys(r.tier for r in results))
    variants = list(dict.fromkeys(r.variant for r in results))
    for variant in variants:
        for tier in tiers:
            rows = [r for r in results if r.variant == variant and r.tier == tier]
            if rows:
                lines.append(_row(f"{variant} / {tier}", rows))
        rows = [r for r in results if r.variant == variant]
        lines.append(_row(f"**{variant} / all**", rows))
    return "\n".join(lines)


def build_report(results: list[EpisodeResult], args: argparse.Namespace) -> str:
    variants = ", ".join(f"`{name}`" for name in dict.fromkeys(r.variant for r in results))
    return (
        "# Phase 3 — per-tier evaluation\n\n"
        f"- suite: `{args.suite}`\n"
        f"- tiers: {', '.join(args.tiers)}\n"
        f"- maps per tier: {args.maps_per_tier}\n"
        f"- seeds: {', '.join(str(s) for s in args.seeds)}\n"
        f"- variants: {variants}\n"
        f"- device: `{getattr(args, 'device', 'cpu')}`\n"
        f"- ticks per episode: {args.ticks}\n\n"
        f"{summarize(results)}\n\n"
        "> Metrics come from `privileged_state()` and are used for evaluation only.\n"
        "> Treat the numbers as placeholders until a trained PPO checkpoint replaces `submission/weights`.\n"
    )


def generated_specs(
    tiers,
    per_tier: int,
    ticks: int,
    seed0: int | None = None,
) -> list[MapSpec]:
    """Generate eval maps. ``seed0=None`` uses the held-out 1M+ seeds."""
    out = Path(tempfile.mkdtemp(prefix="doom-eval-"))
    specs: list[MapSpec] = []
    for ti, tier in enumerate(tiers):
        if tier not in MAP_TIERS:
            raise ValueError(f"unknown tier {tier!r}; expected one of {MAP_TIERS}")
        if seed0 is None:
            base = HELD_OUT_SEEDS[tier]
            seeds = [
                base[i] if i < len(base) else EVAL_SEED_BASE + ti * 10_000 + i
                for i in range(per_tier)
            ]
        else:
            seeds = [seed0 + 1000 * ti + i for i in range(per_tier)]
        for i, seed in enumerate(seeds):
            layout = generate_layout(tier, seed=seed)
            path = write_wad(layout, out / f"{tier}_{i}.wad")
            specs.append(MapSpec(str(path), "MAP01", ticks, tier))
    return specs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("generated", "custom"), default="generated")
    parser.add_argument("--maps", nargs="+", default=["maps/two_rooms.wad"],
                        help="custom WAD[:MAP] entries (with --suite custom)")
    parser.add_argument("--tiers", nargs="+", default=list(DEFAULT_TIERS), choices=list(MAP_TIERS))
    parser.add_argument("--maps-per-tier", type=int, default=1)
    parser.add_argument("--ticks", type=int, default=2100)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--variant", action="append", default=None,
                        metavar="NAME=SPEC", help="repeatable; SPEC is random or agent:WEIGHTS_DIR")
    parser.add_argument("--json", help="write per-episode results here")
    parser.add_argument("--report", help="write the markdown report here")
    parser.add_argument("--stochastic", action="store_true",
                        help="sample agent actions instead of argmax")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="sampling temperature when --stochastic is set")
    parser.add_argument("--device", default="auto",
                        help="agent compute device: auto | cpu | cuda | cuda:N")
    args = parser.parse_args(argv)

    if args.suite == "generated":
        specs = generated_specs(args.tiers, args.maps_per_tier, args.ticks)
    else:
        specs = [MapSpec.parse(text, args.ticks) for text in args.maps]

    variants = [parse_variant(text) for text in (args.variant or ["random"])]
    results: list[EpisodeResult] = []
    for name, spec in variants:
        results.extend(
            evaluate(
                name,
                spec,
                specs,
                args.seeds,
                device=args.device,
                stochastic=args.stochastic,
                temperature=args.temperature,
            )
        )

    report = build_report(results, args)
    print(report)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(report, encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
