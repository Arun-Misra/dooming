"""Cross-platform vectorized environment wrappers (Windows/macOS-safe).

Uses ``multiprocessing.get_context("spawn")`` strictly — never ``os.fork`` —
and auto-resets finished episodes while preserving ``final_observation`` and
``final_info`` inside each environment's ``info`` dict.
"""

from __future__ import annotations

import multiprocessing as mp
import traceback
from collections.abc import Callable, Sequence
from multiprocessing.connection import Connection
from typing import Any

import numpy as np

try:
    import cloudpickle as _serializer
except ImportError:  # pragma: no cover - stdlib fallback
    import pickle as _serializer

EnvFactory = Callable[[], Any]


class RemoteWorkerError(RuntimeError):
    """Raised in the parent process when a worker subprocess fails."""


def _stack_observations(obs_list: Sequence[Any]) -> Any:
    """Recursively batch a sequence of nested dict/array observations."""
    first = obs_list[0]
    if isinstance(first, dict):
        return {k: _stack_observations([o[k] for o in obs_list]) for k in first}
    if isinstance(first, tuple):
        return tuple(_stack_observations([o[i] for o in obs_list]) for i in range(len(first)))
    return np.stack([np.asarray(o) for o in obs_list], axis=0)


def _step_with_autoreset(env: Any, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
    obs, reward, terminated, truncated, info = env.step(action)
    info = dict(info) if info is not None else {}
    if terminated or truncated:
        info["final_observation"] = obs
        info["final_info"] = dict(info)
        obs, reset_info = env.reset()
        if reset_info:
            info["reset_info"] = reset_info
    return obs, float(reward), bool(terminated), bool(truncated), info


def _worker_loop(
    remote: Connection,
    parent_remote: Connection,
    env_fn_bytes: bytes,
) -> None:
    parent_remote.close()
    env = None
    try:
        env_fn = _serializer.loads(env_fn_bytes)
        env = env_fn()
        while True:
            cmd, payload = remote.recv()
            if cmd == "step":
                remote.send(("ok", _step_with_autoreset(env, payload)))
            elif cmd == "reset":
                seed = payload
                obs, info = env.reset(seed=seed) if seed is not None else env.reset()
                remote.send(("ok", (obs, dict(info) if info is not None else {})))
            elif cmd == "spaces":
                remote.send(("ok", _serializer.dumps((env.observation_space, env.action_space))))
            elif cmd == "call":
                method_name, args, kwargs = payload
                result = getattr(env, method_name)(*args, **kwargs)
                remote.send(("ok", result))
            elif cmd == "get_attr":
                remote.send(("ok", getattr(env, payload)))
            elif cmd == "close":
                remote.send(("ok", None))
                break
            else:
                raise ValueError(f"Unknown worker command: {cmd!r}")
    except EOFError:
        pass
    except BaseException:  # pragma: no cover - surfaced in parent via RemoteWorkerError
        try:
            remote.send(("err", traceback.format_exc()))
        except OSError:
            pass
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        remote.close()


class _BaseVecEnv:
    """Shared interface for ``DummyVecEnv`` and ``SubprocessVecEnv``."""

    num_envs: int
    observation_space: Any
    action_space: Any
    closed: bool

    def reset(self, seed: int | Sequence[int] | None = None) -> tuple[Any, list[dict[str, Any]]]:
        raise NotImplementedError

    def step(
        self, actions: Sequence[Any] | np.ndarray
    ) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        raise NotImplementedError

    def call(self, method_name: str, *args: Any, **kwargs: Any) -> list[Any]:
        raise NotImplementedError

    def call_each(self, method_name: str, per_env_args: Sequence[tuple[Any, ...]]) -> list[Any]:
        raise NotImplementedError

    def get_attr(self, name: str) -> list[Any]:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self) -> _BaseVecEnv:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @staticmethod
    def _expand_seeds(num_envs: int, seed: int | Sequence[int] | None) -> list[int | None]:
        if seed is None:
            return [None] * num_envs
        if isinstance(seed, (int, np.integer)):
            base = int(seed)
            return [base + i for i in range(num_envs)]
        seeds = list(seed)
        if len(seeds) != num_envs:
            raise ValueError(f"Expected {num_envs} seeds, got {len(seeds)}")
        return [int(s) if s is not None else None for s in seeds]


class DummyVecEnv(_BaseVecEnv):
    """In-process sequential vectorized environment for debugging and unit tests."""

    def __init__(self, env_fns: Sequence[EnvFactory]) -> None:
        if not env_fns:
            raise ValueError("env_fns must be non-empty")
        self._envs = [fn() for fn in env_fns]
        self.num_envs = len(self._envs)
        self.observation_space = self._envs[0].observation_space
        self.action_space = self._envs[0].action_space
        self.closed = False

    def reset(self, seed: int | Sequence[int] | None = None) -> tuple[Any, list[dict[str, Any]]]:
        self._ensure_open()
        seeds = self._expand_seeds(self.num_envs, seed)
        obs_list, infos = [], []
        for env, s in zip(self._envs, seeds, strict=True):
            obs, info = env.reset(seed=s) if s is not None else env.reset()
            obs_list.append(obs)
            infos.append(dict(info) if info is not None else {})
        return _stack_observations(obs_list), infos

    def step(
        self, actions: Sequence[Any] | np.ndarray
    ) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        self._ensure_open()
        if len(actions) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} actions, got {len(actions)}")
        obs_list, rewards, terms, truncs, infos = [], [], [], [], []
        for env, action in zip(self._envs, actions, strict=True):
            obs, r, term, trunc, info = _step_with_autoreset(env, action)
            obs_list.append(obs)
            rewards.append(r)
            terms.append(term)
            truncs.append(trunc)
            infos.append(info)
        return (
            _stack_observations(obs_list),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(terms, dtype=bool),
            np.asarray(truncs, dtype=bool),
            infos,
        )

    def call(self, method_name: str, *args: Any, **kwargs: Any) -> list[Any]:
        self._ensure_open()
        return [getattr(env, method_name)(*args, **kwargs) for env in self._envs]

    def call_each(self, method_name: str, per_env_args: Sequence[tuple[Any, ...]]) -> list[Any]:
        self._ensure_open()
        if len(per_env_args) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} arg tuples, got {len(per_env_args)}")
        return [getattr(env, method_name)(*args) for env, args in zip(self._envs, per_env_args, strict=True)]

    def get_attr(self, name: str) -> list[Any]:
        self._ensure_open()
        return [getattr(env, name) for env in self._envs]

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for env in self._envs:
            try:
                env.close()
            except Exception:
                pass

    def _ensure_open(self) -> None:
        if self.closed:
            raise RuntimeError("DummyVecEnv is closed")


class SubprocessVecEnv(_BaseVecEnv):
    """Spawn-based subprocess vectorized environment (Windows/macOS/Linux safe)."""

    def __init__(self, env_fns: Sequence[EnvFactory], *, start_method: str = "spawn") -> None:
        if not env_fns:
            raise ValueError("env_fns must be non-empty")
        if start_method == "fork":
            raise ValueError("fork is forbidden; use 'spawn' for Windows/macOS safety")

        self.num_envs = len(env_fns)
        self.closed = False
        self._remotes: list[Connection] = []
        self._processes: list[mp.Process] = []

        ctx = mp.get_context(start_method)
        try:
            for idx, fn in enumerate(env_fns):
                parent_remote, child_remote = ctx.Pipe()
                payload = _serializer.dumps(fn)
                proc = ctx.Process(
                    target=_worker_loop,
                    args=(child_remote, parent_remote, payload),
                    name=f"doomrl-env-{idx}",
                    daemon=True,
                )
                proc.start()
                child_remote.close()
                self._remotes.append(parent_remote)
                self._processes.append(proc)

            for remote in self._remotes:
                remote.send(("spaces", None))
            spaces = [_serializer.loads(raw) for raw in self._collect()]
            self.observation_space, self.action_space = spaces[0]
        except Exception:
            self.close()
            raise

    def _collect(self) -> list[Any]:
        results = []
        for idx, remote in enumerate(self._remotes):
            try:
                status, payload = remote.recv()
            except EOFError as exc:
                raise RemoteWorkerError(f"Worker {idx} exited unexpectedly") from exc
            if status == "err":
                raise RemoteWorkerError(f"Worker {idx} raised an exception:\n{payload}")
            results.append(payload)
        return results

    def reset(self, seed: int | Sequence[int] | None = None) -> tuple[Any, list[dict[str, Any]]]:
        self._ensure_open()
        seeds = self._expand_seeds(self.num_envs, seed)
        for remote, s in zip(self._remotes, seeds, strict=True):
            remote.send(("reset", s))
        pairs = self._collect()
        obs_list = [p[0] for p in pairs]
        infos = [p[1] for p in pairs]
        return _stack_observations(obs_list), infos

    def step(
        self, actions: Sequence[Any] | np.ndarray
    ) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        self._ensure_open()
        if len(actions) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} actions, got {len(actions)}")
        for remote, action in zip(self._remotes, actions, strict=True):
            remote.send(("step", action))
        results = self._collect()
        obs_list, rewards, terms, truncs, infos = zip(*results, strict=True)
        return (
            _stack_observations(obs_list),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(terms, dtype=bool),
            np.asarray(truncs, dtype=bool),
            list(infos),
        )

    def call(self, method_name: str, *args: Any, **kwargs: Any) -> list[Any]:
        self._ensure_open()
        for remote in self._remotes:
            remote.send(("call", (method_name, args, kwargs)))
        return self._collect()

    def call_each(self, method_name: str, per_env_args: Sequence[tuple[Any, ...]]) -> list[Any]:
        self._ensure_open()
        if len(per_env_args) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} arg tuples, got {len(per_env_args)}")
        for remote, args in zip(self._remotes, per_env_args, strict=True):
            remote.send(("call", (method_name, args, {})))
        return self._collect()

    def get_attr(self, name: str) -> list[Any]:
        self._ensure_open()
        for remote in self._remotes:
            remote.send(("get_attr", name))
        return self._collect()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for remote in self._remotes:
            try:
                remote.send(("close", None))
            except OSError:
                pass
        for remote in self._remotes:
            try:
                remote.recv()
            except (EOFError, OSError):
                pass
            try:
                remote.close()
            except OSError:
                pass
        for proc in self._processes:
            proc.join(timeout=3.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)

    def _ensure_open(self) -> None:
        if self.closed:
            raise RuntimeError("SubprocessVecEnv is closed")


def make_vec_env(
    env_fns: Sequence[EnvFactory],
    *,
    subprocess: bool = True,
) -> _BaseVecEnv:
    """Create a vectorized environment (spawn subprocesses by default, or in-process)."""
    if subprocess:
        return SubprocessVecEnv(env_fns, start_method="spawn")
    return DummyVecEnv(env_fns)
