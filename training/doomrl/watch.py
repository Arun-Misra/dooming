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
import json
import math
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from training.doomrl.reward import RewardConfig, ShapedDoomEnv
from training.doomrl.visualize import png_bytes, ray_occupancy

PAGE = b"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DOOM agent - live</title>
<style>
:root{--bg:#0b0d10;--panel:#12161c;--line:#232a35;--text:#c9d1d9;--muted:#8b949e;
      --accent:#7ee787;--blue:#58a6ff;--orange:#f0883e;--red:#ff7b72}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(1200px 600px at 50% -10%,#18202b 0%,var(--bg) 55%);
     color:var(--text);font:14px/1.4 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;min-height:100vh}
.wrap{max-width:1180px;margin:0 auto;padding:22px 22px 28px}
header{display:flex;align-items:baseline;justify-content:space-between;gap:16px;margin-bottom:14px}
h1{margin:0;font-size:18px;letter-spacing:.04em;font-weight:650}
h1 span{color:var(--accent)}
.sub{color:var(--muted);font-size:12px}
.badge{display:inline-flex;align-items:center;gap:7px;border:1px solid var(--line);
       background:var(--panel);padding:5px 9px;border-radius:999px;font-size:11px;color:var(--muted)}
.dot{width:7px;height:7px;border-radius:50%;background:var(--accent);box-shadow:0 0 10px var(--accent);animation:pulse 1.6s infinite}
@keyframes pulse{50%{opacity:.35}}
.screen{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:10px;
        box-shadow:0 18px 50px rgba(0,0,0,.35)}
.screen img{display:block;width:100%;height:auto;image-rendering:pixelated;border-radius:8px;background:#000}
.labels{display:grid;grid-template-columns:420fr 240fr 420fr;gap:10px;margin-top:7px;color:var(--muted);
        font-size:10px;letter-spacing:.14em;text-transform:uppercase}
.labels span:nth-child(2){text-align:center}
.labels span:last-child{text-align:right}
.cards{display:grid;grid-template-columns:repeat(9,1fr);gap:8px;margin:12px 0 10px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:8px 10px;min-width:0}
.card b{display:block;font:600 14px/1.2 ui-monospace,SFMono-Regular,Consolas,monospace;color:var(--text);
        white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.card span{display:block;font-size:10px;color:var(--muted);letter-spacing:.08em;text-transform:uppercase;margin-bottom:4px}
.status{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;color:var(--muted);
        font:12px ui-monospace,SFMono-Regular,Consolas,monospace;border-top:1px solid var(--line);padding-top:10px}
.status b{color:var(--text);font-weight:500}
.legend{display:flex;gap:16px;flex-wrap:wrap;color:var(--muted);font-size:11px;margin-top:8px}
.sw{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.ok{color:var(--accent)}.warn{color:var(--orange)}.bad{color:var(--red)}.blue{color:var(--blue)}
@media(max-width:820px){.cards{grid-template-columns:repeat(4,1fr)}.labels{display:none}}
</style></head><body>
<div class="wrap">
<header>
  <div><h1>DOOM <span>RL</span> - live policy</h1>
  <div class="sub">real observations - real policy - no privileged state at inference</div></div>
  <div class="badge"><span class="dot"></span><span id="conn">live</span></div>
</header>
<div class="screen"><img id="i" src="/frame.png" alt="live DOOM frame"></div>
<div class="labels"><span>game</span><span>ego rays</span><span>memory map</span></div>
<div class="cards">
  <div class="card"><span>stage</span><b id="m_stage">-</b></div>
  <div class="card"><span>exit rate</span><b id="m_exit">-</b></div>
  <div class="card"><span>episodes</span><b id="m_eps">-</b></div>
  <div class="card"><span>deaths</span><b id="m_deaths">-</b></div>
  <div class="card"><span>mean return</span><b id="m_ret">-</b></div>
  <div class="card"><span>intrinsic</span><b id="m_int">-</b></div>
  <div class="card"><span>explore</span><b id="m_explore">-</b></div>
  <div class="card"><span>steps/s</span><b id="m_sps">-</b></div>
  <div class="card"><span>attack</span><b id="m_attack">-</b></div>
</div>
<div class="status">
  <div><b id="f_ep">episode -</b> | step <b id="f_step">-</b> | total <b id="f_total">-</b>
       | <b id="f_outcome">-</b> | <b id="f_action">-</b> | map <b id="f_map">-</b></div>
  <div><b id="f_return">-</b> this episode | <span id="f_last">-</span> | weights <b id="f_age">-</b></div>
</div>
<div class="legend">
  <span><i class="sw" style="background:#afafaf"></i>walls seen</span>
  <span><i class="sw" style="background:#468cff"></i>trail</span>
  <span><i class="sw" style="background:#50dc78"></i>player</span>
  <span>exit is a USE switch on a wall - rays cannot see it</span>
</div>
</div>
<script>
const $=id=>document.getElementById(id);
let pending=false;
setInterval(()=>{if(pending)return;pending=true;const n=new Image();
  n.onload=()=>{ $('i').src=n.src; pending=false; };
  n.onerror=()=>{pending=false;};
  n.src='/frame.png?t='+Date.now();},80);
const num=(v,d=2)=>v==null||Number.isNaN(Number(v))?'-':Number(v).toFixed(d);
const pct=v=>v==null||Number.isNaN(Number(v))?'-':(100*Number(v)).toFixed(1)+'%';
async function tick(){
  try{
    const c=new AbortController(); const t=setTimeout(()=>c.abort(),1500);
    const r=await fetch('/status.json?t='+Date.now(),{signal:c.signal,cache:'no-store'});
    clearTimeout(t);
    const s=await r.json();
    $('conn').textContent=s.connected?'live':'reconnecting';
    const f=s.fields||{}, m=s.metrics||{};
    $('f_ep').textContent='episode '+(f.episode??'-');
    $('f_step').textContent=f.step??'-'; $('f_total').textContent=f.total??'-';
    $('f_outcome').textContent=f.outcome??'-'; $('f_action').textContent=f.action??'-';
    $('f_map').textContent=f.map??'-';
    $('f_return').textContent=num(f.episode_return,2);
    $('f_last').textContent='last: exit '+num(f.last_exit,1)+' / explore '+num(f.last_explore,2)+' / dmg '+num(f.last_damage,2);
    $('f_age').textContent=(f.weights_age==null?'-':num(f.weights_age,0)+'s ago');
    $('m_stage').textContent=m.curriculum_stage??'-';
    $('m_exit').textContent=pct(m.curriculum_exit_rate);
    $('m_eps').textContent=m.episodes??'-';
    $('m_deaths').textContent=m.deaths??'-';
    $('m_ret').textContent=num(m.mean_return,2);
    $('m_int').textContent=pct(m.intrinsic_share);
    $('m_explore').textContent=num(m.reward_explore_return_mean,3);
    $('m_sps').textContent=num(m.sps,1);
    $('m_attack').textContent=pct(m.attack_frac);
    const oc=$('f_outcome'); oc.className=f.outcome==='exit'?'ok':f.outcome==='died'?'bad':'';
  }catch(e){ $('conn').textContent='reconnecting'; }
}
setInterval(tick,500); tick();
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
        # Long episodes accumulate a lot of ray endpoints; thin before drawing.
        if len(walls) > 60_000:
            walls = walls[:: max(1, len(walls) // 60_000)]
        if len(trail) > 20_000:
            trail = trail[:: max(1, len(trail) // 20_000)]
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
        self._frame = png_bytes(np.zeros((360, 1080, 3), np.uint8))
        self._status = "loading..."
        self._fields: dict[str, Any] = {}
        self._metrics: dict[str, Any] = {}

    def update(self, image: np.ndarray) -> None:
        data = png_bytes(image)
        with self._lock:
            self._frame = data

    def set_status(self, text: str) -> None:
        with self._lock:
            self._status = text

    def set_fields(self, **fields: Any) -> None:
        with self._lock:
            self._fields.update(fields)
            self._status = (
                f"episode {self._fields.get('episode', '-')} | "
                f"step {self._fields.get('step', '-')} | "
                f"total {self._fields.get('total', '-')} | "
                f"{self._fields.get('outcome', '-')} | "
                f"{self._fields.get('device', '-')}"
            )

    def set_metrics(self, metrics: dict[str, Any]) -> None:
        with self._lock:
            self._metrics = dict(metrics)

    def frame(self) -> bytes:
        with self._lock:
            return self._frame

    def status(self) -> str:
        with self._lock:
            return self._status

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "connected": True,
                "status": self._status,
                "fields": dict(self._fields),
                "metrics": dict(self._metrics),
            }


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
            elif self.path.startswith("/status.json"):
                body = json.dumps(live.snapshot()).encode()
                self._write(body, "application/json; charset=utf-8")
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


def _macro_name(action: np.ndarray, macro: np.ndarray, names: tuple[str, ...]) -> str:
    matches = np.flatnonzero((macro == np.asarray(action, np.int8)).all(axis=1))
    return names[int(matches[0])] if len(matches) else "?"


def _read_training_metrics(weights_path: str) -> dict[str, Any]:
    """Read the latest metrics record of the run that owns ``weights_path``."""
    path = Path(weights_path).resolve().parents[1] / "metrics.jsonl"
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 16384))
            lines = f.read().decode("utf-8", "replace").strip().splitlines()
        record = json.loads(lines[-1]) if lines else {}
    except (OSError, ValueError):
        return {}
    keys = (
        "curriculum_stage",
        "curriculum_exit_rate",
        "episodes",
        "deaths",
        "mean_return",
        "intrinsic_share",
        "exit_share",
        "sps",
        "reward_explore_return_mean",
        "reward_total_return_mean",
        "attack_frac",
    )
    return {key: record.get(key) for key in keys}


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
    from training.doomrl.models import MACRO_ACTION_NAMES

    live = _Live()
    if args.mode == "web":
        live.set_status(f"server on http://localhost:{args.port} - loading env...")
        serve(live, args.port)
        url = f"http://localhost:{args.port}"
        print(f"live view: {url}")
        if not args.no_open:
            webbrowser.open(url)

    env = ShapedDoomEnv(
        make_env(args.map, args.map_name, episode_ticks=args.ticks, render_buffers=True),
        RewardConfig(),
        max_steps=args.max_steps,
    )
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
        next_metrics = 0.0
        last_frame = None
        try:
            while args.episodes == 0 or episode < args.episodes:
                obs, _ = env.reset(seed=args.seed + episode)
                agent.reset()
                world = WorldMap()
                episode += 1
                steps = 0
                ep_return = 0.0
                last_breakdown: dict[str, float] = {}
                action_name = "-"
                outcome = "running"
                if args.mode == "web":
                    live.set_fields(
                        episode=episode,
                        step=0,
                        total=total_steps,
                        outcome="running",
                        device=str(agent.device),
                        action="-",
                        episode_return=0.0,
                        map=Path(args.map).name,
                    )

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
                                    live.set_fields(outcome="reloaded")
                            except Exception as exc:  # keep the stream alive on partial writes
                                print(f"reload skipped: {type(exc).__name__}: {exc}")

                    action = agent.act(obs, stochastic=args.stochastic)
                    action_name = _macro_name(action, agent.macro, MACRO_ACTION_NAMES)

                    obs, reward, terminated, truncated, info = env.step(action)
                    steps += 1
                    total_steps += 1
                    ep_return += float(reward)
                    last_breakdown = info.get("reward_breakdown") or {}

                    if args.mode == "web":
                        world.update(env.privileged_state(), obs["rays"])
                        last_frame = _compose(obs["rgb"], obs["rays"], world)
                        live.update(last_frame)
                        live.set_fields(
                            episode=episode,
                            step=steps,
                            total=total_steps,
                            outcome=outcome,
                            device=str(agent.device),
                            action=action_name,
                            episode_return=ep_return,
                            last_exit=last_breakdown.get("exit", 0.0),
                            last_explore=last_breakdown.get("explore", 0.0),
                            last_damage=last_breakdown.get("damage_taken", 0.0),
                        )
                        if time.time() >= next_metrics:
                            next_metrics = time.time() + 2.0
                            live.set_metrics(_read_training_metrics(weights_path))
                            try:
                                age = time.time() - os.path.getmtime(weights_path)
                            except OSError:
                                age = None
                            live.set_fields(weights_age=age)

                    target = total_steps * step_seconds
                    delay = target - (time.perf_counter() - started)
                    if delay > 0:
                        time.sleep(delay)

                    if terminated or truncated:
                        outcome = (
                            "exit" if info.get("exit_reached") else ("died" if terminated else "tick cap")
                        )
                        if args.mode == "web":
                            live.set_fields(
                                episode=episode,
                                step=steps,
                                total=total_steps,
                                outcome=outcome,
                                action=action_name,
                                episode_return=ep_return,
                            )
                        print(f"episode {episode}: {steps} steps, {outcome}, return {ep_return:.2f}")
                        break
        except KeyboardInterrupt:
            print("stopped by user")
    finally:
        env.close()
        if args.save_last and last_frame is not None:
            Path(args.save_last).parent.mkdir(parents=True, exist_ok=True)
            Path(args.save_last).write_bytes(png_bytes(last_frame))
            print(f"saved {args.save_last}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
