"""Training-only BFS expert and behaviour-cloning collector.

The final submission never imports this file.  The expert uses privileged map
geometry to produce macro-action labels; a recurrent policy is then trained to
imitate those labels from ordinary observations.  This is teacher/student
distillation, not an inference-time rule tree.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from training.doomrl.models import (
    MACRO_ACTION_NAMES,
    MACRO_ACTIONS,
    DoomActorCritic,
    macro_to_buttons,
)
from training.doomrl.obs import OBS_NORM_STATS, encode_obs
from training.doomrl.ppo import load_checkpoint

CELL = 96
_DIRS = ((0, 1, 0.0), (-1, 0, 90.0), (0, -1, 180.0), (1, 0, 270.0))  # dc, dr, angle
_NAME_TO_IDX = {name: i for i, name in enumerate(MACRO_ACTION_NAMES)}


def _load_matching(module, state: dict) -> list[str]:
    """Load only tensors whose shape matches the current architecture.

    `strict=False` still raises on a size mismatch, and the global-map encoder
    changed shape, so filter explicitly. Base checkpoints never trained those
    weights anyway.
    """
    target = module.state_dict()
    keep = {k: v for k, v in state.items() if k in target and tuple(target[k].shape) == tuple(v.shape)}
    module.load_state_dict(keep, strict=False)
    return sorted(set(target) - set(keep))


def _load_layout(wad_path: str):
    from training.mapgen import generate_layout

    path = Path(wad_path).resolve()
    manifest = path.parent.parent / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    for rec in data["maps"]:
        if Path(rec["wad_path"]).resolve() == path:
            return generate_layout(rec["tier"], int(rec["seed"]))
    raise FileNotFoundError(f"no manifest record for {path}")


def _cell(layout, x: float, y: float) -> tuple[int, int]:
    h = layout.grid.shape[0]
    return h - 1 - int(y // layout.cell_size), int(x // layout.cell_size)


def _bfs_next(grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]):
    h, w = grid.shape
    if start == goal:
        return None
    prev: dict[tuple[int, int], tuple[int, int]] = {}
    q = deque([start])
    seen = {start}
    while q:
        r, c = q.popleft()
        for dr, dc, _ in _DIRS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w):
                continue
            if int(grid[nr, nc]) < 0 or (nr, nc) in seen:
                continue
            seen.add((nr, nc))
            prev[(nr, nc)] = (r, c)
            if (nr, nc) == goal:
                node = goal
                while prev.get(node) != start:
                    node = prev[node]
                return node
            q.append((nr, nc))
    return None


def _angle_diff(desired: float, current: float) -> float:
    return (desired - current + 180.0) % 360.0 - 180.0


def _key_cells(layout) -> list[tuple[int, int]]:
    cells: list[tuple[int, int]] = []
    meta = layout.meta or {}
    first = meta.get("key_cell")
    if first is not None:
        cells.append(tuple(first))
    for cell in meta.get("key_cells", []) or []:
        cell = tuple(cell)
        if cell not in cells:
            cells.append(cell)
    return cells


def expert_action(layout, priv: dict, obs: dict) -> int:
    grid = layout.grid
    x, y = float(priv["x"]), float(priv["y"])
    cur = _cell(layout, x, y)
    er, ec, edir = layout.exit_edge
    goal = (er, ec)
    keys = np.asarray(priv.get("keys", []), dtype=np.float32).reshape(-1)
    if keys.size:
        candidates = _key_cells(layout)
        colors = list((layout.meta or {}).get("key_colors") or [])
        color_idx = {
            "blue": 0,
            "yellow": 1,
            "red": 2,
            "blue_skull": 3,
            "yellow_skull": 4,
            "red_skull": 5,
        }
        unheld: list[tuple[int, int]] = []
        if colors and len(colors) == len(candidates):
            unheld = [
                cell
                for cell, color in zip(candidates, colors)
                if color_idx.get(str(color)) is not None
                and not keys[color_idx[str(color)]]
            ]
        if unheld:
            goal = min(
                unheld,
                key=lambda cell: abs(cell[0] - cur[0]) + abs(cell[1] - cur[1]),
            )
        elif not colors:
            held = int(keys.sum())
            if candidates and held < len(candidates):
                goal = min(
                    candidates,
                    key=lambda cell: abs(cell[0] - cur[0]) + abs(cell[1] - cur[1]),
                )

    if cur == goal and goal == (er, ec):
        desired = {"E": 0.0, "N": 90.0, "W": 180.0, "S": 270.0}[edir]
        diff = _angle_diff(desired, float(priv["angle"]))
        if abs(diff) > 12.0:
            return _NAME_TO_IDX["TURN_LEFT" if diff > 0 else "TURN_RIGHT"]
        # The switch is on the wall; enter the cell far enough that USE is in
        # range (ray 0 is straight ahead and the wall is visible).
        if float(np.asarray(obs["rays"]["distance"])[0]) > 0.06:
            return _NAME_TO_IDX["FORWARD"]
        return _NAME_TO_IDX["USE"]
    if cur == goal:
        goal = (er, ec)

    hit = np.asarray(obs["rays"]["hit_type"])
    dist = np.asarray(obs["rays"]["distance"])
    enemies = np.flatnonzero(hit == 4)
    if enemies.size:
        j = int(enemies[np.argmin(dist[enemies])])
        if float(dist[j]) < 0.8:
            rel = j * (360.0 / len(hit))
            if rel > 180.0:
                rel -= 360.0
            if abs(rel) > 10.0:
                return _NAME_TO_IDX["TURN_LEFT" if rel > 0 else "TURN_RIGHT"]
            return _NAME_TO_IDX["ATTACK"]

    nxt = _bfs_next(grid, cur, goal)
    if nxt is None:
        return _NAME_TO_IDX["FORWARD"]
    dr, dc = nxt[0] - cur[0], nxt[1] - cur[1]
    desired = math.degrees(math.atan2(-dr, dc)) % 360.0
    diff = _angle_diff(desired, float(priv["angle"]))

    hit = np.asarray(obs["rays"]["hit_type"])
    dist = np.asarray(obs["rays"]["distance"])
    enemy_close = bool(((hit == 4) & (dist < 0.35)).any())
    if enemy_close and abs(diff) < 25.0:
        return _NAME_TO_IDX["FORWARD_ATTACK"]

    if abs(diff) > 18.0:
        return _NAME_TO_IDX["TURN_LEFT" if diff > 0 else "TURN_RIGHT"]

    # Use the layout cell, not just the narrow centre rays: a door can be
    # off-centre and still block the next BFS cell.
    door_cells = {(int(d.row), int(d.col)) for d in layout.doors}
    if nxt in door_cells:
        return _NAME_TO_IDX["FORWARD_USE"]

    # Doors are hit type 2; locked doors are type 3. Forward-use opens either
    # when the matching key is held.
    ahead = np.concatenate([hit[:5], hit[-4:]])
    if bool(((ahead == 2) | (ahead == 3)).any()):
        return _NAME_TO_IDX["FORWARD_USE"]
    return _NAME_TO_IDX["FORWARD"]


def run_expert(wad_path: str, ticks: int = 2100) -> dict:
    from doom_env import make_env

    layout = _load_layout(wad_path)
    env = make_env(wad_path, "MAP01", episode_ticks=ticks, render_buffers=False)
    obs, _ = env.reset(seed=0)
    steps = cells = kills = 0
    visited: set[tuple[int, int]] = set()
    try:
        while True:
            priv = env.privileged_state()
            visited.add(_cell(layout, float(priv["x"]), float(priv["y"])))
            action = expert_action(layout, priv, obs)
            obs, _, term, trunc, info = env.step(macro_to_buttons(action))
            steps += 1
            if term or trunc:
                break
        final = env.privileged_state()
        kills = int(final.get("kills", 0))
        return {
            "outcome": "exit" if final.get("exit_reached") else ("died" if final.get("dead") else "tick"),
            "steps": steps,
            "cells": len(visited),
            "kills": kills,
        }
    finally:
        env.close()


def _load_model(path: str, device: torch.device) -> DoomActorCritic:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"]
    model = DoomActorCritic()
    if any(str(k).startswith("mlp_head.") for k in state):
        model.mlp_head = torch.nn.Sequential(
            torch.nn.Linear(256, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, len(MACRO_ACTION_NAMES)),
        )
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    return model


def collect(map_dir: str, out_path: str, base: str, *, ticks: int = 2100,
            max_maps: int = 0, start_index: int = 0, use_rgb: bool = False,
            device: str = "cuda") -> dict:
    from doom_env import make_env

    dev = torch.device(device)
    model = _load_model(base, dev)
    captured: dict[str, torch.Tensor] = {}

    def hook(_module, inputs, _output):
        captured["h"] = inputs[0].detach()

    handle = model.policy_head.register_forward_hook(hook)
    maps = sorted(Path(map_dir).glob("*.wad"))
    if start_index > 0:
        maps = maps[start_index:]
    if max_maps > 0:
        maps = maps[:max_maps]

    X: list[np.ndarray] = []
    y: list[int] = []
    R: list[np.ndarray] = []
    exits = 0
    try:
        for i, path in enumerate(maps):
            layout = _load_layout(str(path))
            env = make_env(str(path), "MAP01", episode_ticks=ticks, render_buffers=use_rgb)
            obs, _ = env.reset(seed=0)
            hidden = model.init_hidden(1, device=dev)
            prev = np.zeros(9, dtype=np.float32)
            ep_X: list[np.ndarray] = []
            ep_y: list[int] = []
            ep_R: list[np.ndarray] = []
            outcome = "tick"
            try:
                while True:
                    priv = env.privileged_state()
                    action = expert_action(layout, priv, obs)
                    enc = encode_obs(obs, device=dev)
                    prev_t = torch.as_tensor(prev, dtype=torch.float32, device=dev).unsqueeze(0)
                    with torch.no_grad():
                        _, _, hidden = model(enc, hidden, prev_buttons=prev_t)
                    ep_X.append(captured["h"].squeeze(0).float().cpu().numpy())
                    ep_y.append(action)
                    if use_rgb:
                        ep_R.append(np.asarray(obs["rgb"])[::2, ::2].copy())
                    buttons = macro_to_buttons(step_action)
                    prev = buttons.astype(np.float32)
                    obs, _, term, trunc, _ = env.step(buttons)
                    if term or trunc:
                        break
                final = env.privileged_state()
                outcome = "exit" if final.get("exit_reached") else (
                    "died" if final.get("dead") else "tick"
                )
            finally:
                env.close()
            if outcome == "exit":
                exits += 1
                X.extend(ep_X)
                y.extend(ep_y)
                if use_rgb:
                    R.extend(ep_R)
            if (i + 1) % 10 == 0 or i == 0:
                print(f"{i + 1}/{len(maps)} {path.name} {outcome} samples={len(X)}", flush=True)
    finally:
        handle.remove()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr_X = np.asarray(X, dtype=np.float32)
    arr_y = np.asarray(y, dtype=np.int64)
    if use_rgb:
        np.savez_compressed(out, X=arr_X, y=arr_y, R=np.asarray(R, dtype=np.uint8))
    else:
        np.savez_compressed(out, X=arr_X, y=arr_y)
    summary = {"maps": len(maps), "exits": exits, "samples": int(len(y)), "out": str(out)}
    print(json.dumps(summary), flush=True)
    return summary


def train_bc(data_path: str, out_dir: str, base: str, *, epochs: int = 20,
             lr: float = 1e-3, use_mlp: bool = False, device: str = "cuda") -> dict:
    dev = torch.device(device)
    data = np.load(data_path)
    X = torch.as_tensor(data["X"], dtype=torch.float32, device=dev)
    y = torch.as_tensor(data["y"], dtype=torch.long, device=dev)
    model = _load_model(base, dev)
    if use_mlp:
        head = getattr(model, "mlp_head", None)
        if head is None:
            head = torch.nn.Sequential(
                torch.nn.Linear(256, 256),
                torch.nn.ReLU(),
                torch.nn.Linear(256, len(MACRO_ACTION_NAMES)),
            )
        model.mlp_head = head.to(dev)
        for param in model.parameters():
            param.requires_grad_(False)
        for param in head.parameters():
            param.requires_grad_(True)
        opt = torch.optim.Adam(head.parameters(), lr=lr)
    else:
        for name, param in model.named_parameters():
            if not name.startswith("policy_head"):
                param.requires_grad_(False)
        opt = torch.optim.Adam(model.policy_head.parameters(), lr=lr)
    counts = torch.bincount(y, minlength=len(MACRO_ACTION_NAMES)).float().clamp(min=1.0)
    weights = (counts.sum() / counts).clamp(max=8.0)
    last = 0.0
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(X.shape[0], device=dev)
        total = 0.0
        for start in range(0, X.shape[0], 256):
            idx = perm[start:start + 256]
            logits = model.mlp_head(X[idx]) if use_mlp else model.policy_head(X[idx])
            loss = F.cross_entropy(logits, y[idx], weight=weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
        last = total / max(1, X.shape[0])
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"epoch {epoch}/{epochs} ce={last:.4f}", flush=True)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": {"use_depth": False, "hidden_dim": 256, "num_actions": len(MACRO_ACTION_NAMES),
                          "gmap_channels": 6, "gmap_pool": 6,
                          "gmap_skip": bool(X.shape[1] > 256)},
        "obs_norm_stats": OBS_NORM_STATS,
        "trained": True,
        "use_mlp_head": bool(use_mlp),
    }
    torch.save(payload, out / "policy.pt")
    summary = {"samples": int(X.shape[0]), "epochs": epochs, "ce": last, "out": str(out / "policy.pt")}
    print(json.dumps(summary), flush=True)
    return summary


def train_rgb(data_path: str, out_dir: str, base: str, *, epochs: int = 30,
              lr: float = 5e-4, device: str = "cuda") -> dict:
    """Train an RGB adapter + fused head on collected [h, rgb] samples."""
    import importlib.util
    import sys

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("submission_model", root / "submission" / "model.py")
    if spec is None or spec.loader is None:
        raise ImportError("submission/model.py missing")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    dev = torch.device(device)
    ckpt = torch.load(base, map_location="cpu", weights_only=False)
    policy = mod.DoomPolicy()
    _load_matching(policy, ckpt["model_state_dict"])
    policy.to(dev)
    for param in policy.parameters():
        param.requires_grad_(False)
    for param in policy.rgb_encoder.parameters():
        param.requires_grad_(True)
    for param in policy.rgb_head.parameters():
        param.requires_grad_(True)
    data = np.load(data_path)
    X = torch.as_tensor(data["X"], dtype=torch.float32, device=dev)
    R = torch.as_tensor(data["R"], dtype=torch.uint8, device=dev)
    y = torch.as_tensor(data["y"], dtype=torch.long, device=dev)
    opt = torch.optim.Adam(
        list(policy.rgb_encoder.parameters()) + list(policy.rgb_head.parameters()), lr=lr
    )
    counts = torch.bincount(y, minlength=len(MACRO_ACTION_NAMES)).float().clamp(min=1.0)
    weights = (counts.sum() / counts).clamp(max=8.0)
    last = 0.0
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(X.shape[0], device=dev)
        total = 0.0
        for start in range(0, X.shape[0], 256):
            idx = perm[start:start + 256]
            rgb = R[idx].float().permute(0, 3, 1, 2) / 255.0
            feat = policy.rgb_encoder(rgb)
            logits = policy.rgb_head(torch.cat([X[idx], feat], dim=-1))
            loss = F.cross_entropy(logits, y[idx], weight=weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
        last = total / max(1, X.shape[0])
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"rgb epoch {epoch}/{epochs} ce={last:.4f}", flush=True)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": policy.state_dict(),
        "model_config": {"use_depth": False, "hidden_dim": 256, "num_actions": len(MACRO_ACTION_NAMES),
                          "gmap_channels": 6, "gmap_pool": 6,
                          "gmap_skip": bool(X.shape[1] > 256)},
        "obs_norm_stats": OBS_NORM_STATS,
        "trained": True,
        "use_rgb": True,
        "use_mlp_head": False,
    }
    torch.save(payload, out / "policy.pt")
    summary = {"samples": int(X.shape[0]), "epochs": epochs, "ce": last, "out": str(out / "policy.pt")}
    print(json.dumps(summary), flush=True)
    return summary


def collect_gmap(map_dir: str, out_path: str, base: str, *, ticks: int = 2100,
                 max_maps: int = 0, start_index: int = 0, device: str = "cuda",
                 gmap_ent: bool = False, gmap_thick: bool = False,
                 student: bool = False) -> dict:
    """Collect (gru feature, persistent global map image, expert action)."""
    import importlib.util
    import sys

    from doom_env import make_env

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("submission_model", root / "submission" / "model.py")
    if spec is None or spec.loader is None:
        raise ImportError("submission/model.py missing")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    dev = torch.device(device)
    ckpt = torch.load(base, map_location="cpu", weights_only=False)
    norm = ckpt.get("obs_norm_stats", mod.OBS_NORM_STATS)
    # build the head at the recorded width first, so a trained student checkpoint
    # (including its head) actually loads instead of being re-initialised
    policy = mod.DoomPolicy(gmap_skip=True, gmap_ent=gmap_ent)
    _load_matching(policy, ckpt["model_state_dict"])
    policy.to(dev).eval()
    policy.use_gmap = True
    policy.gmap_skip = True
    policy.gmap_ent = gmap_ent
    policy.gmap_thick = gmap_thick
    # the rollout head must accept whatever feature layout we are recording
    _in = 256 + 128 + 128 + 64 + (96 if gmap_ent else 0)
    if int(policy.gmap_head[0].in_features) != _in:
        policy.gmap_head = torch.nn.Sequential(
            torch.nn.Linear(_in, 256), torch.nn.ReLU(),
            torch.nn.Linear(256, len(MACRO_ACTION_NAMES)),
        ).to(dev)
    captured: dict[str, torch.Tensor] = {}
    handle = policy.gmap_head.register_forward_hook(
        lambda _m, inputs, _o: captured.__setitem__("h", inputs[0][:, :256].detach())
    )
    handle_r = policy.ray_encoder.register_forward_hook(
        lambda _m, _i, o: captured.__setitem__("r", o.detach())
    )
    handle_v = policy.vitals_encoder.register_forward_hook(
        lambda _m, _i, o: captured.__setitem__("v", o.detach())
    )
    handle_e = policy.entity_encoder.register_forward_hook(
        lambda _m, _i, o: captured.__setitem__("e", o.detach())
    )
    maps = sorted(Path(map_dir).glob("*.wad"))
    if start_index > 0:
        maps = maps[start_index:]
    if max_maps > 0:
        maps = maps[:max_maps]
    X: list[np.ndarray] = []
    G: list[np.ndarray] = []
    y: list[int] = []
    exits = 0
    try:
        for i, path in enumerate(maps):
            layout = _load_layout(str(path))
            env = make_env(str(path), "MAP01", episode_ticks=ticks, render_buffers=False)
            obs, _ = env.reset(seed=0)
            hidden = policy.init_hidden(1, device=dev)
            prev = np.zeros(9, dtype=np.float32)
            try:
                while True:
                    priv = env.privileged_state()
                    action = expert_action(layout, priv, obs)
                    enc = mod.encode_obs(obs, device=dev, norm_stats=norm)
                    prev_t = torch.as_tensor(prev, dtype=torch.float32, device=dev).unsqueeze(0)
                    with torch.no_grad():
                        logits, _, hidden = policy(enc, hidden, prev_buttons=prev_t)
                    step_action = action
                    if student:
                        # DAgger: act with the student, label with the expert. The
                        # student's own mistakes put the map/features in the states
                        # where the expert's correction is actually needed.
                        step_action = int(torch.distributions.Categorical(logits=logits).sample().item())
                    if hidden.gmap is not None:
                        G.append(hidden.gmap.squeeze(0).byte().cpu().numpy())
                        blocks = [
                            captured["h"].squeeze(0).float().cpu().numpy(),
                            captured["r"].squeeze(0).float().cpu().numpy(),
                            captured["v"].squeeze(0).float().cpu().numpy(),
                        ]
                        if gmap_ent:
                            blocks.append(captured["e"].squeeze(0).float().cpu().numpy())
                        X.append(np.concatenate(blocks))
                        y.append(action)
                    buttons = macro_to_buttons(step_action)
                    prev = buttons.astype(np.float32)
                    obs, _, term, trunc, _ = env.step(buttons)
                    if term or trunc:
                        break
                final = env.privileged_state()
                if final.get("exit_reached"):
                    exits += 1
            finally:
                env.close()
            if (i + 1) % 10 == 0 or i == 0:
                print(f"gmap {i+1}/{len(maps)} {path.name} exits={exits} samples={len(y)}", flush=True)
    finally:
        handle.remove()
        handle_r.remove()
        handle_v.remove()
        handle_e.remove()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=np.asarray(X, np.float32), G=np.asarray(G, np.uint8), y=np.asarray(y, np.int64))
    summary = {"maps": len(maps), "exits": exits, "samples": int(len(y)), "out": str(out)}
    print(json.dumps(summary), flush=True)
    return summary


def train_gmap(data_path: str, out_dir: str, base: str, *, epochs: int = 20,
               lr: float = 5e-4, device: str = "cuda",
               class_weight: str = "balanced", dither_scale: float = 1.0,
               smooth: float = 0.0, smooth_epochs: int = 0,
               save_every: int = 0, gmap_thick: bool = False) -> dict:
    """Train the persistent-map encoder/head on [gru feature, global map]."""
    import importlib.util
    import sys

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("submission_model", root / "submission" / "model.py")
    if spec is None or spec.loader is None:
        raise ImportError("submission/model.py missing")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    dev = torch.device(device)
    ckpt = torch.load(base, map_location="cpu", weights_only=False)
    policy = mod.DoomPolicy()
    _load_matching(policy, ckpt["model_state_dict"])
    policy.to(dev)
    policy.use_gmap = True
    for param in policy.parameters():
        param.requires_grad_(False)
    for param in policy.gmap_encoder.parameters():
        param.requires_grad_(True)
    for param in policy.gmap_head.parameters():
        param.requires_grad_(True)
    data = np.load(data_path)
    X = torch.as_tensor(data["X"], dtype=torch.float32, device=dev)
    G_np = np.ascontiguousarray(data["G"], dtype=np.uint8)
    y = torch.as_tensor(data["y"], dtype=torch.long, device=dev)
    # Rebuild the head for the stored feature width: 256 (frozen GRU) or
    # 448 = GRU + ray encoder + vitals encoder when the skip connection is used.
    in_dim = int(X.shape[1]) + 128
    if int(policy.gmap_head[0].in_features) != in_dim:
        policy.gmap_head = torch.nn.Sequential(
            torch.nn.Linear(in_dim, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, len(MACRO_ACTION_NAMES)),
        ).to(dev)
        for param in policy.gmap_head.parameters():
            param.requires_grad_(True)
    opt = torch.optim.Adam(
        list(policy.gmap_encoder.parameters()) + list(policy.gmap_head.parameters()), lr=lr
    )
    # Inverse-frequency weighting over-samples rarely taken actions. The expert
    # never stops on exploration maps, so up-weighting ATTACK/TURN there makes the
    # student dither in place; "none" keeps the student's action marginal equal to
    # the expert's.
    if class_weight == "none":
        weights = None
    else:
        counts = torch.bincount(y, minlength=len(MACRO_ACTION_NAMES)).float().clamp(min=1.0)
        weights = (counts.sum() / counts).clamp(max=8.0)
        if dither_scale != 1.0:
            for i, name in enumerate(MACRO_ACTION_NAMES):
                if name in ("NOOP", "BACKWARD", "BACKWARD_ATTACK"):
                    weights[i] *= dither_scale
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def _snapshot() -> dict:
        return {
            "model_state_dict": {k: v.detach().clone() for k, v in policy.state_dict().items()},
            "model_config": {"use_depth": False, "hidden_dim": 256,
                             "num_actions": len(MACRO_ACTION_NAMES),
                             "gmap_channels": 6, "gmap_pool": 6,
                             "gmap_skip": bool(X.shape[1] > 256),
                             "gmap_ent": bool(X.shape[1] >= 544),
                             "gmap_thick": bool(gmap_thick)},
            "obs_norm_stats": ckpt.get("obs_norm_stats", OBS_NORM_STATS),
            "trained": True,
            "use_gmap": True,
            "use_mlp_head": False,
            "use_rgb": False,
        }

    last = 0.0
    rng = np.random.default_rng(0)
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(X.shape[0])
        total = 0.0
        for start in range(0, X.shape[0], 256):
            sel = torch.as_tensor(perm[start:start + 256], dtype=torch.long, device=dev)
            # Maps stay on host memory: 6 x 96 x 96 per sample is too large for VRAM.
            g = torch.as_tensor(G_np[perm[start:start + 256]], dtype=torch.float32, device=dev)
            feat = policy.gmap_encoder(g)
            logits = policy.gmap_head(torch.cat([X[sel], feat], dim=-1))
            loss = F.cross_entropy(logits, y[sel], weight=weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(sel)
        last = total / max(1, X.shape[0])
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"gmap epoch {epoch}/{epochs} ce={last:.4f}", flush=True)
        if save_every and epoch % save_every == 0:
            torch.save(_snapshot(), out / f"epoch{epoch:03d}.pt")
            print(f"saved {out / f'epoch{epoch:03d}.pt'}", flush=True)

    # Hesitation is a temporal artefact: per-step cloning has no idea that the
    # previous decision exists, so an uncertain policy flip-flops between moving
    # and turning. Fine-tune on contiguous windows with a KL penalty between
    # consecutive action distributions. Samples are stored in episode order, so a
    # window is a real trajectory fragment; only the model decides what to do.
    if smooth > 0.0 and smooth_epochs > 0:
        W, B = 24, 16
        n = X.shape[0]
        if n > W + B:
            steps = max(1, n // (B * W))
            for epoch in range(1, smooth_epochs + 1):
                tot_ce = tot_kl = 0.0
                for _ in range(steps):
                    starts = rng.integers(0, n - W - 1, size=B)
                    idx2d = starts[:, None] + np.arange(W)[None, :]
                    g = torch.as_tensor(G_np[idx2d], dtype=torch.float32, device=dev)
                    feat = policy.gmap_encoder(g.reshape(B * W, *g.shape[2:])).reshape(B, W, -1)
                    sel = torch.as_tensor(idx2d.reshape(-1), dtype=torch.long, device=dev)
                    logits = policy.gmap_head(
                        torch.cat([X[sel].reshape(B, W, -1), feat], dim=-1)
                    )
                    tgt = torch.as_tensor(idx2d, dtype=torch.long, device=dev).reshape(-1)
                    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y[tgt], weight=weights)
                    logp = F.log_softmax(logits, dim=-1)
                    kl = (logp[:, 1:].exp() * (logp[:, 1:] - logp[:, :-1])).sum(-1).mean()
                    loss = ce + smooth * kl
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    tot_ce += float(ce.item())
                    tot_kl += float(kl.item())
                print(f"smooth epoch {epoch}/{smooth_epochs} ce={tot_ce/steps:.4f} "
                      f"kl={tot_kl/steps:.4f}", flush=True)
    torch.save(_snapshot(), out / "policy.pt")
    summary = {"samples": int(X.shape[0]), "epochs": epochs, "ce": last, "out": str(out / "policy.pt")}
    print(json.dumps(summary), flush=True)
    return summary


def dagger_collect(map_dir: str, out_path: str, weights: str, *, max_maps: int = 0,
                   start_index: int = 0, temperature: float = 0.7,
                   device: str = "cuda") -> dict:
    """Student rollouts labelled by the expert (DAgger correction set)."""
    from doom_env import make_env

    dev = torch.device(device)
    model = _load_model(weights, dev)
    captured: dict[str, torch.Tensor] = {}
    handle = model.policy_head.register_forward_hook(
        lambda _m, inputs, _o: captured.__setitem__("h", inputs[0].detach())
    )
    maps = sorted(Path(map_dir).glob("*.wad"))
    if start_index > 0:
        maps = maps[start_index:]
    if max_maps > 0:
        maps = maps[:max_maps]
    X: list[np.ndarray] = []
    y: list[int] = []
    try:
        for i, path in enumerate(maps):
            layout = _load_layout(str(path))
            env = make_env(str(path), "MAP01", episode_ticks=2100, render_buffers=False)
            obs, _ = env.reset(seed=0)
            hidden = model.init_hidden(1, device=dev)
            prev = np.zeros(9, dtype=np.float32)
            try:
                while True:
                    priv = env.privileged_state()
                    label = expert_action(layout, priv, obs)
                    enc = encode_obs(obs, device=dev)
                    prev_t = torch.as_tensor(prev, dtype=torch.float32, device=dev).unsqueeze(0)
                    with torch.no_grad():
                        logits, _, hidden = model(enc, hidden, prev_buttons=prev_t)
                    X.append(captured["h"].squeeze(0).float().cpu().numpy())
                    y.append(label)
                    student = int(
                        torch.distributions.Categorical(
                            logits=logits / max(1e-3, temperature)
                        ).sample().item()
                    )
                    buttons = macro_to_buttons(student)
                    prev = buttons.astype(np.float32)
                    obs, _, term, trunc, _ = env.step(buttons)
                    if term or trunc:
                        break
            finally:
                env.close()
            if (i + 1) % 10 == 0 or i == 0:
                print(f"dagger {i+1}/{len(maps)} {path.name} samples={len(y)}", flush=True)
    finally:
        handle.remove()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr_X = np.asarray(X, dtype=np.float32)
    arr_y = np.asarray(y, dtype=np.int64)
    np.savez_compressed(out, X=arr_X, y=arr_y)
    summary = {"maps": len(maps), "samples": int(len(y)), "out": str(out)}
    print(json.dumps(summary), flush=True)
    return summary


def online_bc(map_dir: str, out_dir: str, base: str, *, max_maps: int = 0,
              epochs: int = 1, lr: float = 2e-5, device: str = "cuda") -> dict:
    """Full-model teacher forcing on expert trajectories (all weights update)."""
    from doom_env import make_env
    from training.doomrl.models import RecurrentState

    dev = torch.device(device)
    model = _load_model(base, dev)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    maps = sorted(Path(map_dir).glob("*.wad"))
    if max_maps > 0:
        maps = maps[:max_maps]
    total_steps = 0
    exits = 0
    last = 0.0
    for epoch in range(epochs):
        for i, path in enumerate(maps):
            layout = _load_layout(str(path))
            env = make_env(str(path), "MAP01", episode_ticks=2100, render_buffers=False)
            obs, _ = env.reset(seed=0)
            hidden = model.init_hidden(1, device=dev)
            prev = np.zeros(9, dtype=np.float32)
            ep_loss = 0.0
            outcome = "tick"
            try:
                while True:
                    priv = env.privileged_state()
                    action = expert_action(layout, priv, obs)
                    enc = encode_obs(obs, device=dev)
                    prev_t = torch.as_tensor(prev, dtype=torch.float32, device=dev).unsqueeze(0)
                    logits, _, hidden = model(enc, hidden, prev_buttons=prev_t)
                    loss = F.cross_entropy(logits, torch.tensor([action], device=dev))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()
                    ep_loss += float(loss.item())
                    total_steps += 1
                    hidden = RecurrentState(hidden.gru.detach(), hidden.spatial.detach())
                    buttons = macro_to_buttons(step_action)
                    prev = buttons.astype(np.float32)
                    obs, _, term, trunc, _ = env.step(buttons)
                    if term or trunc:
                        break
                final = env.privileged_state()
                outcome = "exit" if final.get("exit_reached") else (
                    "died" if final.get("dead") else "tick"
                )
                if outcome == "exit":
                    exits += 1
            finally:
                env.close()
            last = ep_loss / max(1, total_steps)
            if (i + 1) % 5 == 0 or i == 0:
                print(
                    f"epoch {epoch+1} map {i+1}/{len(maps)} {path.name} "
                    f"{outcome} steps={total_steps} exits={exits} ce={last:.4f}",
                    flush=True,
                )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": {"use_depth": False, "hidden_dim": 256, "num_actions": len(MACRO_ACTION_NAMES),
                          "gmap_channels": 6, "gmap_pool": 6,
                          "gmap_skip": bool(X.shape[1] > 256)},
        "obs_norm_stats": OBS_NORM_STATS,
        "trained": True,
        "use_mlp_head": False,
    }
    torch.save(payload, out / "policy.pt")
    summary = {"maps": len(maps), "steps": total_steps, "exits": exits, "ce": last, "out": str(out / "policy.pt")}
    print(json.dumps(summary), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default=None)
    parser.add_argument("--ticks", type=int, default=2100)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--maps", default=None, help="directory of .wad maps to collect")
    parser.add_argument("--data", default="training/data/bc_combat.npz")
    parser.add_argument("--out", default="training/runs/bc_combat")
    parser.add_argument("--base", default="training/runs/run_balanced_maps500/checkpoints/best.pt")
    parser.add_argument("--max-maps", type=int, default=0)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mlp", action="store_true", help="train a nonlinear policy head")
    parser.add_argument("--rgb", action="store_true", help="store 60x80 RGB frames with BC samples")
    parser.add_argument("--train-rgb", action="store_true", help="train RGB adapter/head from --data")
    parser.add_argument("--collect-gmap", action="store_true", help="collect global-map BC samples")
    parser.add_argument("--gmap-ent", action="store_true", help="include entity/key features in map BC samples")
    parser.add_argument("--gmap-thick", action="store_true", help="thicken obstacle marks in the global map")
    parser.add_argument("--student-actions", action="store_true", help="DAgger: rollout with the student, label with the expert")
    parser.add_argument("--train-gmap", action="store_true", help="train global-map encoder/head")
    parser.add_argument("--online", action="store_true", help="full-model online behaviour cloning")
    parser.add_argument("--dagger", action="store_true", help="collect student rollouts with expert labels")
    parser.add_argument("--class-weight", default="balanced", choices=("balanced", "none"),
                        help="balanced = inverse frequency; none = match expert marginal")
    parser.add_argument("--dither-scale", type=float, default=1.0,
                        help="extra multiplier on NOOP/BACKWARD class weights")
    parser.add_argument("--smooth", type=float, default=0.0,
                        help="weight of the consecutive-action KL smoothness penalty")
    parser.add_argument("--smooth-epochs", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=0,
                        help="write epochNNN.pt snapshots every N epochs")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.test:
        if not args.map:
            parser.error("--map is required with --test")
        print(json.dumps(run_expert(args.map, args.ticks)))
        return 0
    if args.collect:
        if not args.maps:
            parser.error("--maps is required with --collect")
        collect(args.maps, args.data, args.base, ticks=args.ticks,
                max_maps=args.max_maps, start_index=args.start_index,
                use_rgb=args.rgb, device=args.device)
        return 0
    if args.train:
        train_bc(args.data, args.out, args.base, epochs=args.epochs,
                 lr=args.lr, use_mlp=args.mlp, device=args.device)
        return 0
    if args.online:
        if not args.maps:
            parser.error("--maps is required with --online")
        online_bc(args.maps, args.out, args.base, max_maps=args.max_maps,
                  epochs=args.epochs, lr=args.lr, device=args.device)
        return 0
    if args.dagger:
        if not args.maps:
            parser.error("--maps is required with --dagger")
        dagger_collect(args.maps, args.data,
                       args.base if args.base else "training/runs/bc_combat/policy.pt",
                       max_maps=args.max_maps, start_index=args.start_index,
                       device=args.device)
        return 0
    if args.train_rgb:
        train_rgb(args.data, args.out, args.base, epochs=args.epochs,
                  lr=args.lr, device=args.device)
        return 0
    if args.collect_gmap:
        if not args.maps:
            parser.error("--maps is required with --collect-gmap")
        collect_gmap(args.maps, args.data, args.base, ticks=args.ticks,
                     max_maps=args.max_maps, start_index=args.start_index,
                     device=args.device, gmap_ent=args.gmap_ent,
                     gmap_thick=args.gmap_thick, student=args.student_actions)
        return 0
    if args.train_gmap:
        train_gmap(args.data, args.out, args.base, epochs=args.epochs,
               class_weight=args.class_weight, dither_scale=args.dither_scale,
               smooth=args.smooth, smooth_epochs=args.smooth_epochs,
               save_every=args.save_every, gmap_thick=args.gmap_thick,
                   lr=args.lr, device=args.device)
        return 0
    parser.error("pass --test, --collect, or --train")


if __name__ == "__main__":
    raise SystemExit(main())
