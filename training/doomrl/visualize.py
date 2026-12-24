"""Visualise an episode: game frames, ego occupancy, ConvGRU memory, trajectory.

Produces plain PNGs with no third-party dependencies (stdlib `zlib` + `struct`), so
it runs anywhere the training env runs. These are training/analysis artefacts — the
agent itself never uses them.

Usage:
    uv run python -m training.doomrl.visualize --map maps/two_rooms.wad --steps 200 --every 10
    uv run python -m training.doomrl.visualize --map maps/two_rooms.wad --weights submission/weights/policy.pt --device cuda

Outputs (in --out):
    frame_XXXXX.png    low-res RGB the agent actually receives
    rays_XXXXX.png     ego-centric occupancy derived from the 64 rays (what it perceives)
    memory_XXXXX.png   24 ConvGRU spatial channels, normalised per channel
    depth_XXXXX.png    depth buffer (when render_buffers is on)
    trajectory.png     top-down path from privileged state (analysis only)
    demo.lmp           engine demo, replayable in ViZDoom (with --demo)
    meta.json          run summary and per-step stats
"""

from __future__ import annotations

import argparse
import json
import struct
import zlib
from pathlib import Path

import numpy as np

from doom_env import make_env

HIT_COLORS = {
    0: (24, 24, 24),    # none
    1: (150, 150, 150),  # wall
    2: (210, 180, 60),  # door
    3: (220, 70, 70),   # locked door
    4: (240, 120, 40),  # enemy
    5: (70, 200, 110),  # item
}


def png_bytes(image: np.ndarray) -> bytes:
    """Encode an RGB/greyscale array as an 8-bit PNG (no filtering)."""
    img = np.ascontiguousarray(image)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    if img.shape[2] == 4:
        img = img[:, :, :3]
    height, width = img.shape[:2]

    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6))
    png += chunk(b"IEND", b"")
    return png


def write_png(path: Path, image: np.ndarray) -> None:
    """Minimal RGB/greyscale PNG writer (8-bit, no filtering)."""
    Path(path).write_bytes(png_bytes(image))


def ray_occupancy(rays: dict, size: int = 256) -> np.ndarray:
    """Top-down ego view: 64 rays drawn from the player, coloured by hit type."""
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[:] = (12, 12, 12)
    centre = size // 2
    distance = np.asarray(rays["distance"], np.float32)
    hit_type = np.asarray(rays["hit_type"], np.int64)
    angles = np.arange(distance.size) * (2 * np.pi / distance.size)
    # index 0 = ahead (up), positive = counter-clockwise
    reach = size / 2 - 4
    for ang, dist, kind in zip(angles, distance, hit_type):
        length = reach * float(dist)
        steps = max(2, int(length))
        xs = (centre + np.sin(ang) * np.linspace(0, length, steps)).astype(int)
        ys = (centre - np.cos(ang) * np.linspace(0, length, steps)).astype(int)
        ok = (xs >= 0) & (xs < size) & (ys >= 0) & (ys < size)
        canvas[ys[ok], xs[ok]] = HIT_COLORS.get(int(kind), (200, 200, 200))
        if ok.any():
            canvas[ys[ok][-1], xs[ok][-1]] = (255, 255, 255)
    canvas[centre - 1:centre + 2, centre - 1:centre + 2] = (60, 160, 255)
    return canvas


def memory_collage(spatial: np.ndarray, scale: int = 8) -> np.ndarray:
    """(24, 16, 16) ConvGRU state -> tiled, per-channel normalised image."""
    channels = spatial.shape[0]
    cols = 6
    rows = (channels + cols - 1) // cols
    cell = spatial.shape[1] * scale
    canvas = np.zeros((rows * cell, cols * cell), np.uint8)
    for i in range(channels):
        channel = spatial[i].astype(np.float32)
        lo, hi = float(channel.min()), float(channel.max())
        norm = (channel - lo) / (hi - lo + 1e-6) if hi > lo else np.zeros_like(channel)
        tile = np.repeat(np.repeat((norm * 255).astype(np.uint8), scale, 0), scale, 1)
        r, c = divmod(i, cols)
        canvas[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = tile
    return np.repeat(np.repeat(canvas, 3, 0), 3, 1)


def draw_trajectory(points: list[tuple[float, float]], size: int = 512) -> np.ndarray:
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[:] = (16, 16, 16)
    if len(points) < 2:
        return canvas
    pts = np.asarray(points, np.float32)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    span = np.maximum(hi - lo, 1.0)
    pad = 20
    scaled = ((pts - lo) / span * (size - 2 * pad) + pad).astype(int)
    for (x0, y0), (x1, y1) in zip(scaled[:-1], scaled[1:]):
        steps = max(2, int(max(abs(x1 - x0), abs(y1 - y0))))
        xs = np.linspace(x0, x1, steps).astype(int)
        ys = np.linspace(y0, y1, steps).astype(int)
        ok = (xs >= 0) & (xs < size) & (ys >= 0) & (ys < size)
        canvas[ys[ok], xs[ok]] = (90, 170, 255)
    canvas[scaled[0, 1] - 3:scaled[0, 1] + 4, scaled[0, 0] - 3:scaled[0, 0] + 4] = (80, 220, 120)
    canvas[scaled[-1, 1] - 3:scaled[-1, 1] + 4, scaled[-1, 0] - 3:scaled[-1, 0] + 4] = (240, 90, 90)
    return canvas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", default="maps/two_rooms.wad")
    parser.add_argument("--map-name", default="MAP01")
    parser.add_argument("--weights", default="submission/weights/policy.pt")
    parser.add_argument("--out", default="training/reports/viz")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ticks", type=int, default=2100)
    parser.add_argument("--demo", action="store_true", help="also record an engine demo (.lmp)")
    args = parser.parse_args(argv)

    import os

    os.environ["DOOM_AGENT_WEIGHTS"] = args.weights
    from submission.agent import DoomAgent

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    env = make_env(args.map, args.map_name, episode_ticks=args.ticks, render_buffers=True)
    try:
        options = {"record_path": str(out / "demo.lmp")} if args.demo else None
        obs, _ = env.reset(seed=args.seed, options=options)
        agent = DoomAgent(env.observation_space, env.action_space, args.device)
        agent.reset()

        points: list[tuple[float, float]] = []
        stats = {"frames": 0, "exit": False, "steps": 0, "cells": 0, "device": str(agent.device)}
        visited: set[tuple[int, int]] = set()

        for step in range(args.steps):
            state = env.privileged_state()
            points.append((state["x"], state["y"]))
            visited.add((int(state["x"] // 64), int(state["y"] // 64)))

            if step % args.every == 0:
                tag = f"{step:05d}"
                write_png(out / f"frame_{tag}.png", obs["rgb"])
                write_png(out / f"rays_{tag}.png", ray_occupancy(obs["rays"]))
                spatial = agent._state.spatial[0].detach().cpu().numpy()  # noqa: SLF001 - analysis tool
                write_png(out / f"memory_{tag}.png", memory_collage(spatial))
                if "depth" in obs:
                    write_png(out / f"depth_{tag}.png", obs["depth"])
                stats["frames"] += 1

            obs, _, terminated, truncated, info = env.step(agent.act(obs))
            stats["steps"] = step + 1
            if terminated or truncated:
                stats["exit"] = bool(info.get("exit_reached"))
                break

        write_png(out / "trajectory.png", draw_trajectory(points))
        stats["cells"] = len(visited)
        (out / "meta.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(json.dumps(stats))
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
