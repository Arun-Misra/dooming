"""Watch the agent play live.

Two display modes:

* ``--mode web`` (default) — serves a live view at http://localhost:8765 and opens a
  browser. This works on machines where the ViZDoom wheel cannot create an SDL
  window; it is plain stdlib HTTP + the repo's PNG encoder, no extra dependencies.
* ``--mode window`` — asks the engine for a native window. The wrapper is headless by
  contract, so this monkeypatches `set_window_visible` for this process only.

The artefact is the same either way: the real observation pipeline, the real policy,
paced to a watchable speed.

Usage:
    uv run python -m training.doomrl.watch --map maps/two_rooms.wad
    uv run python -m training.doomrl.watch --map training/maps/progression_0.wad --speed 0.5
    uv run python -m training.doomrl.watch --mode window --steps 2000 --speed 2
"""

from __future__ import annotations

import argparse
import math
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from training.doomrl.visualize import png_bytes, ray_occupancy

PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>DOOM agent - live</title>
<style>
 body{margin:0;background:#0d0d0d;color:#ccc;font:13px monospace;display:flex;
      flex-direction:column;align-items:center;justify-content:center;height:100vh}
 img{image-rendering:pixelated;border:1px solid #333}
 #s{margin-top:8px;color:#888}
</style></head><body>
<img id="i" width="1080" height="360" src="/frame.png">
<div id="s">connecting...</div>
<script>
const i=document.getElementById('i'), s=document.getElementById('s');
setInterval(()=>{ i.src='/frame.png?t='+Date.now(); }, 80);
setInterval(async()=>{ try{ s.textContent = await (await fetch('/status')).text(); }catch(e){} }, 500);
</script></body></html>"""


def _resize_nearest(image: np.ndarray, height: int, width: int) -> np.ndarray:
    ys = np.linspace(0, image.shape[0] - 1, height).astype(int)
    xs = np.linspace(0, image.shape[1] - 1, width).astype(int)
    return image[ys][:, xs]


class WorldMap:
    """Accumulated occupancy from the agent's own rays, in the privileged world frame.

    This is a *viewer* artefact: the position/heading used to place the rays come from
    `privileged_state()` and are never given to the policy. What it shows is exactly
    the geometry the agent has swept with its 64 rays so far.
    """

    def __init__(self) -> None:
        self._walls: list[np.ndarray] = []
        self._trail: list[tuple[float, float]] = []

    def update(self, state: dict, rays: dict) -> None:
        distance = np.asarray(rays["distance"], np.float32)
        hit = np.asarray(rays["hit_type"], np.int64)
        mask = (hit != 0) & (distance < 1.0)
        if not mask.any():
            return
        heading = math.radians(float(state["angle"]))
        angles = heading + np.arange(distance.size) * (2 * np.pi / distance.size)
        reach = distance * 1024.0
        x = float(state["x"]) + np.cos(angles) * reach
        y = float(state["y"]) + np.sin(angles) * reach
        points = np.stack([x, y], axis=1)
        keep = mask
        # Connect adjacent hits so the wall reads as a line, not a cloud of dots.
        # Adjacent rays are ~5.6 deg apart; at 1000 units that is ~100 units of gap.
        pieces = []
        for i in np.flatnonzero(keep):
            j = (int(i) + 1) % keep.size
            if not keep[j]:
                continue
            p0, p1 = points[i], points[j]
            t = np.linspace(0.0, 1.0, 7)[:, None]
            pieces.append(p0 + (p1 - p0) * t)
        if pieces:
            self._walls.append(np.concatenate(pieces, axis=0))
        else:
            self._walls.append(points[keep])
        self._trail.append((float(state["x"]), float(state["y"])))

    def render(self, height: int = 360, width: int = 420) -> np.ndarray:
        canvas = np.zeros((height, width, 3), np.uint8)
        canvas[:] = (10, 10, 10)
        if not self._walls and not self._trail:
            return canvas
        walls = np.concatenate(self._walls, axis=0) if self._walls else np.zeros((0, 2))
        trail = np.asarray(self._trail, np.float32) if self._trail else np.zeros((0, 2))
        pts = np.concatenate([walls, trail], axis=0)
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
        span = np.maximum(hi - lo, 1.0)
        pad = 8
        scale = min((width - 2 * pad) / span[0], (height - 2 * pad) / span[1])

        def to_px(values: np.ndarray) -> np.ndarray:
            return ((values - lo) * scale + pad).astype(int)

        if len(walls):
            xy = to_px(walls)
            xs = np.clip(xy[:, 0], 0, width - 1)
            ys = np.clip(height - 1 - xy[:, 1], 0, height - 1)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    canvas[np.clip(ys + dy, 0, height - 1), np.clip(xs + dx, 0, width - 1)] = (175, 175, 175)
        if len(trail) > 1:
            xy = to_px(trail)
            xs = np.clip(xy[:, 0], 0, width - 1)
            ys = np.clip(height - 1 - xy[:, 1], 0, height - 1)
            for dy in (0, 1):
                canvas[np.clip(ys + dy, 0, height - 1), xs] = (70, 140, 255)
        if len(trail):
            px, py = to_px(trail[-1])
            x0, y0 = int(np.clip(px, 3, width - 4)), int(np.clip(height - 1 - py, 3, height - 4))
            canvas[y0 - 2:y0 + 3, x0 - 2:x0 + 3] = (80, 220, 120)
        return canvas


class _Live:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame = png_bytes(np.zeros((360, 840, 3), np.uint8))
        self._status = "loading..."

    def update(self, image: np.ndarray) -> None:
        data = png_bytes(image)
        with self._lock:
            self._frame = data

    def set_status(self, text: str) -> None:
        with self._lock:
            self._status = text

    def frame(self) -> bytes:
        with self._lock:
            return self._frame

    def status(self) -> str:
        with self._lock:
            return self._status


def serve(live: _Live, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _write(self, body: bytes, content_type: str) -> None:
            try:
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                pass  # browser refreshed/navigated away; harmless

        def do_GET(self):  # noqa: N802 - stdlib naming
            if self.path.startswith("/frame.png"):
                self._write(live.frame(), "image/png")
            elif self.path.startswith("/status"):
                self._write(live.status().encode(), "text/plain; charset=utf-8")
            else:
                self._write(PAGE, "text/html; charset=utf-8")

        def log_message(self, *_args) -> None:
            pass

        def handle_one_request(self) -> None:
            try:
                super().handle_one_request()
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                pass

    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    httpd.daemon_threads = True
    httpd.handle_error = lambda request, address: None  # keep the console clean
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def _force_visible_window() -> None:
    import vizdoom as vd

    original = vd.DoomGame.set_window_visible

    def visible(self, _flag):
        return original(self, True)

    vd.DoomGame.set_window_visible = visible


def _compose(frame: np.ndarray, rays: dict, world: "WorldMap") -> np.ndarray:
    left = _resize_nearest(frame, 360, 420)
    middle = _resize_nearest(ray_occupancy(rays, size=360), 360, 240)
    right = world.render(360, 420)
    return np.concatenate([left, middle, right], axis=1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", default="maps/two_rooms.wad")
    parser.add_argument("--map-name", default="MAP01")
    parser.add_argument("--weights", default="submission/weights/policy.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mode", choices=("web", "window"), default="web")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max-steps", type=int, default=100_000, help="steps per episode")
    parser.add_argument("--episodes", type=int, default=0, help="0 = keep looping forever")
    parser.add_argument("--ticks", type=int, default=2100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--speed", type=float, default=1.0, help="1.0 = real time")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--no-open", action="store_true", help="do not open a browser")
    parser.add_argument("--reload", type=float, default=0.0,
                        help="seconds between weight-file checks; reload the policy when it changes")
    parser.add_argument("--save-last", default=None, help="write the final composed frame to this PNG")
    args = parser.parse_args(argv)

    if args.mode == "window":
        _force_visible_window()

    os.environ["DOOM_AGENT_WEIGHTS"] = args.weights
    from doom_env import make_env

    from submission.agent import DoomAgent

    live = _Live()
    if args.mode == "web":
        live.set_status(f"server on http://localhost:{args.port} - loading env...")
        serve(live, args.port)
        url = f"http://localhost:{args.port}"
        print(f"live view: {url}")
        if not args.no_open:
            webbrowser.open(url)

    env = make_env(args.map, args.map_name, episode_ticks=args.ticks, render_buffers=True)
    try:
        agent = DoomAgent(env.observation_space, env.action_space, args.device)
        print(f"watching {args.map} on {agent.device} | mode={args.mode} | speed {args.speed}x")

        step_seconds = 4.0 / 35.0 / max(0.01, args.speed)
        started = time.perf_counter()
        total_steps = 0
        episode = 0
        weights_path = os.environ["DOOM_AGENT_WEIGHTS"]
        last_mtime = os.path.getmtime(weights_path) if os.path.exists(weights_path) else 0.0
        next_check = time.time() + args.reload if args.reload else float("inf")
        last_frame = None
        try:
            while args.episodes == 0 or episode < args.episodes:
                obs, _ = env.reset(seed=args.seed + episode)
                agent.reset()
                world = WorldMap()
                episode += 1
                steps = 0
                outcome = "running"
                if args.mode == "web":
                    live.set_status(f"episode {episode} | starting | device={agent.device}")

                while steps < args.max_steps:
                    if args.reload and time.time() >= next_check:
                        next_check = time.time() + args.reload
                        try:
                            mtime = os.path.getmtime(weights_path)
                        except OSError:
                            mtime = last_mtime
                        if mtime > last_mtime:
                            last_mtime = mtime
                            try:
                                agent = DoomAgent(env.observation_space, env.action_space, args.device)
                                agent.reset()
                                if args.mode == "web":
                                    live.set_status(f"reloaded weights | episode {episode}")
                            except Exception as exc:  # keep the stream alive on partial writes
                                print(f"reload skipped: {type(exc).__name__}: {exc}")

                    if args.stochastic:
                        buttons, agent._state = agent.policy.act_obs(  # noqa: SLF001 - viewer only
                            obs, agent._state, norm_stats=agent.norm_stats, deterministic=False
                        )
                        action = np.asarray(buttons, np.int8)
                    else:
                        action = agent.act(obs)

                    obs, _, terminated, truncated, info = env.step(action)
                    steps += 1
                    total_steps += 1

                    if args.mode == "web":
                        world.update(env.privileged_state(), obs["rays"])
                        last_frame = _compose(obs["rgb"], obs["rays"], world)
                        live.update(last_frame)
                        live.set_status(
                            f"episode {episode} | step {steps} | total {total_steps} | {outcome} | {agent.device}"
                        )

                    target = total_steps * step_seconds
                    delay = target - (time.perf_counter() - started)
                    if delay > 0:
                        time.sleep(delay)

                    if terminated or truncated:
                        outcome = (
                            "exit" if info.get("exit_reached") else ("died" if terminated else "tick cap")
                        )
                        if args.mode == "web":
                            live.set_status(
                                f"episode {episode} finished: {outcome} | total {total_steps}"
                            )
                        print(f"episode {episode}: {steps} steps, {outcome}")
                        break
        except KeyboardInterrupt:
            print("stopped by user")
    finally:
        env.close()
        if args.save_last and last_frame is not None:
            from pathlib import Path

            Path(args.save_last).parent.mkdir(parents=True, exist_ok=True)
            Path(args.save_last).write_bytes(png_bytes(last_frame))
            print(f"saved {args.save_last}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
