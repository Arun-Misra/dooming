"""Recurrent PPO with GAE, truncated-BPTT minibatches, curiosity, and checkpoints.

Integrates with Krish's ``obs.encode_obs`` and ``models.DoomActorCritic``
(GRU(256) + 24-ch ConvGRU spatial memory, 22 macro-actions -> MultiBinary(9)),
and optional Phase 3 ``IntrinsicCuriosity`` auxiliary heads. Training-only.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .models import (
    MACRO_ACTIONS,
    SPATIAL_MEM_CHANNELS,
    SPATIAL_MEM_GRID,
    DoomActorCritic,
    RecurrentState,
    macro_to_buttons,
)
from .obs import OBS_NORM_STATS, encode_obs

if TYPE_CHECKING:
    from .curriculum import CurriculumManager
    from .intrinsic import IntrinsicCuriosity

_ATTACK_ACTION_IDS = np.flatnonzero(MACRO_ACTIONS[:, 6] == 1)


@dataclass(slots=True)
class PPOConfig:
    """Hyperparameters for recurrent PPO."""

    rollout_steps: int = 128
    num_minibatches: int = 4
    chunk_len: int = 32
    update_epochs: int = 4
    gamma: float = 0.995
    gae_lambda: float = 0.98
    clip_coef: float = 0.2
    clip_vloss: bool = True
    vf_coef: float = 0.5
    ent_coef: float = 0.005
    lr: float = 3e-4
    adam_eps: float = 1e-5
    anneal_lr: bool = True
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.03
    normalize_advantages: bool = True


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones_after: torch.Tensor,
    next_value: torch.Tensor,
    *,
    gamma: float,
    gae_lambda: float,
    bootstrap_values: torch.Tensor | None = None,
    truncated_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation (GAE-Lambda) over (T, B) rollouts."""
    t_len, batch = rewards.shape
    advantages = torch.zeros((t_len, batch), dtype=torch.float32, device=rewards.device)
    last_gae = torch.zeros(batch, dtype=torch.float32, device=rewards.device)

    done_f = dones_after.to(torch.float32)
    trunc_b = (
        truncated_mask.to(torch.bool)
        if truncated_mask is not None
        else torch.zeros((t_len, batch), dtype=torch.bool, device=rewards.device)
    )

    for t in reversed(range(t_len)):
        base_next_val = next_value if t == t_len - 1 else values[t + 1]
        next_nonterminal = 1.0 - done_f[t]
        if bootstrap_values is not None and trunc_b[t].any():
            eff_next_val = torch.where(trunc_b[t], bootstrap_values[t], base_next_val)
            eff_nonterminal = torch.where(trunc_b[t], torch.ones_like(next_nonterminal), next_nonterminal)
        else:
            eff_next_val = base_next_val
            eff_nonterminal = next_nonterminal

        delta = rewards[t] + gamma * eff_next_val * eff_nonterminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns


def _explained_variance(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    var_y = torch.var(y_true)
    if float(var_y) < 1e-8:
        return 0.0
    return float(1.0 - torch.var(y_true - y_pred) / var_y)


def _mask_hidden(hidden: RecurrentState, reset_mask: torch.Tensor) -> RecurrentState:
    """Zero both GRU and ConvGRU spatial states where ``reset_mask`` is True."""
    keep = (~reset_mask.bool()).to(hidden.gru.dtype)
    return RecurrentState(
        gru=hidden.gru * keep.view(1, -1, 1),
        spatial=hidden.spatial * keep.view(-1, 1, 1, 1),
    )


def _select_hidden(hidden: RecurrentState, indices: list[int] | torch.Tensor) -> RecurrentState:
    return RecurrentState(
        gru=hidden.gru[:, indices, :],
        spatial=hidden.spatial[indices],
    )


class RolloutBuffer:
    """Stores encoded ``(T, B, ...)`` transitions and ``RecurrentState`` on CPU."""

    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        hidden_dim: int,
        *,
        use_depth: bool = False,
        spatial_channels: int = SPATIAL_MEM_CHANNELS,
        spatial_grid: int = SPATIAL_MEM_GRID,
    ) -> None:
        self.rollout_steps = rollout_steps
        self.num_envs = num_envs
        self.hidden_dim = hidden_dim
        self.use_depth = use_depth

        self.obs: dict[str, torch.Tensor] = {
            "rays": torch.zeros((rollout_steps, num_envs, 7, 64), dtype=torch.float32),
            "vitals": torch.zeros((rollout_steps, num_envs, 17), dtype=torch.float32),
            "entity_features": torch.zeros((rollout_steps, num_envs, 32, 5), dtype=torch.float32),
            "entity_type": torch.zeros((rollout_steps, num_envs, 32), dtype=torch.int64),
            "entity_mask": torch.zeros((rollout_steps, num_envs, 32), dtype=torch.bool),
        }
        if use_depth:
            self.obs["depth"] = torch.zeros((rollout_steps, num_envs, 1, 120, 160), dtype=torch.float32)

        self.hiddens = torch.zeros((rollout_steps, num_envs, hidden_dim), dtype=torch.float32)
        self.spatial_hiddens = torch.zeros(
            (rollout_steps, num_envs, spatial_channels, spatial_grid, spatial_grid),
            dtype=torch.float32,
        )
        self.episode_starts = torch.zeros((rollout_steps, num_envs), dtype=torch.bool)
        self.actions = torch.zeros((rollout_steps, num_envs), dtype=torch.int64)
        self.prev_buttons = torch.zeros((rollout_steps, num_envs, 9), dtype=torch.float32)
        self.log_probs = torch.zeros((rollout_steps, num_envs), dtype=torch.float32)
        self.values = torch.zeros((rollout_steps, num_envs), dtype=torch.float32)
        self.rewards = torch.zeros((rollout_steps, num_envs), dtype=torch.float32)
        self.intrinsic_rewards = torch.zeros((rollout_steps, num_envs), dtype=torch.float32)
        self.dones_after = torch.zeros((rollout_steps, num_envs), dtype=torch.bool)
        self.truncated_after = torch.zeros((rollout_steps, num_envs), dtype=torch.bool)
        self.bootstrap_values = torch.zeros((rollout_steps, num_envs), dtype=torch.float32)
        self._ptr = 0

    def reset(self) -> None:
        self._ptr = 0

    @property
    def full(self) -> bool:
        return self._ptr >= self.rollout_steps

    def add(
        self,
        *,
        encoded_obs: dict[str, torch.Tensor],
        hidden_in: RecurrentState,
        episode_start: torch.Tensor,
        action: torch.Tensor,
        log_prob: torch.Tensor,
        value: torch.Tensor,
        reward: np.ndarray | torch.Tensor,
        done_after: np.ndarray | torch.Tensor,
        intrinsic_reward: np.ndarray | torch.Tensor | None = None,
        truncated_after: np.ndarray | torch.Tensor | None = None,
        bootstrap_value: torch.Tensor | None = None,
        prev_buttons: torch.Tensor | None = None,
    ) -> None:
        if self._ptr >= self.rollout_steps:
            raise IndexError("RolloutBuffer is full; call reset() before adding more steps")
        t = self._ptr
        for key, buf in self.obs.items():
            buf[t].copy_(encoded_obs[key].detach().cpu())
        self.hiddens[t].copy_(hidden_in.gru.squeeze(0).detach().cpu())
        self.spatial_hiddens[t].copy_(hidden_in.spatial.detach().cpu())
        self.episode_starts[t].copy_(episode_start.detach().cpu().to(torch.bool))
        self.actions[t].copy_(action.detach().cpu().to(torch.int64))
        if prev_buttons is not None:
            self.prev_buttons[t].copy_(torch.as_tensor(prev_buttons, dtype=torch.float32))
        else:
            self.prev_buttons[t].zero_()
        self.log_probs[t].copy_(log_prob.detach().cpu())
        self.values[t].copy_(value.detach().cpu())
        self.rewards[t].copy_(torch.as_tensor(reward, dtype=torch.float32))
        if intrinsic_reward is not None:
            self.intrinsic_rewards[t].copy_(torch.as_tensor(intrinsic_reward, dtype=torch.float32))
        else:
            self.intrinsic_rewards[t].zero_()
        self.dones_after[t].copy_(torch.as_tensor(done_after, dtype=torch.bool))
        if truncated_after is not None:
            self.truncated_after[t].copy_(torch.as_tensor(truncated_after, dtype=torch.bool))
        else:
            self.truncated_after[t].zero_()
        if bootstrap_value is not None:
            self.bootstrap_values[t].copy_(bootstrap_value.detach().cpu())
        else:
            self.bootstrap_values[t].zero_()
        self._ptr += 1


def save_checkpoint(
    path: str | Path,
    *,
    model: DoomActorCritic,
    optimizer: torch.optim.Optimizer,
    global_step: int,
    update: int,
    ppo_config: PPOConfig,
    curiosity: IntrinsicCuriosity | None = None,
    curiosity_optimizer: torch.optim.Optimizer | None = None,
    curriculum: CurriculumManager | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Atomically save model weights, optimizer state, curiosity/curriculum state, and norm stats."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp")
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "global_step": int(global_step),
        "update": int(update),
        "model_config": {
            "use_depth": model.use_depth,
            "hidden_dim": model.hidden_dim,
            "num_actions": model.num_actions,
        },
        "ppo_config": asdict(ppo_config),
        "obs_norm_stats": OBS_NORM_STATS,
    }
    if curiosity is not None:
        payload["curiosity_state_dict"] = curiosity.state_dict()
        payload["curiosity_extra"] = curiosity.extra_state_dict()
    if curiosity_optimizer is not None:
        payload["curiosity_optimizer_state_dict"] = curiosity_optimizer.state_dict()
    if curriculum is not None:
        payload["curriculum_state_dict"] = curriculum.state_dict()
    if extra:
        payload["extra"] = extra
    torch.save(payload, tmp_path)
    tmp_path.replace(target)
    return target


def _partial_load(module: nn.Module, state: dict[str, torch.Tensor]) -> list[str]:
    """Copy matching tensors, padding larger dimensions with the module's init."""
    current = module.state_dict()
    missing: list[str] = []
    for key, value in state.items():
        target = current.get(key)
        if target is None:
            missing.append(key)
            continue
        if target.shape == value.shape:
            target.copy_(value)
            continue
        if all(a >= b for a, b in zip(target.shape, value.shape, strict=True)):
            slices = tuple(slice(0, b) for b in value.shape)
            target[slices].copy_(value[slices])
        else:
            missing.append(key)
    module.load_state_dict(current)
    return missing


def load_checkpoint(
    path: str | Path,
    model: DoomActorCritic,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    curiosity: IntrinsicCuriosity | None = None,
    curiosity_optimizer: torch.optim.Optimizer | None = None,
    curriculum: CurriculumManager | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint saved by ``save_checkpoint`` into model and optional components."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    old_state = ckpt["model_state_dict"]
    new_state = model.state_dict()
    missing: list[str] = []
    warm = "warp_gate" not in old_state
    for key, value in old_state.items():
        target = new_state.get(key)
        if target is None:
            missing.append(key)
            continue
        if target.shape == value.shape:
            target.copy_(value)
        elif key == "policy_head.weight" and value.shape[0] <= target.shape[0]:
            target[: value.shape[0]].copy_(value)
            warm = True
        elif key == "policy_head.bias" and value.shape[0] <= target.shape[0]:
            target[: value.shape[0]].copy_(value)
            # Extra actions (weapon switch) start unlikely, not randomly selected.
            target[value.shape[0] :] = -2.0
            warm = True
        else:
            missing.append(key)
            warm = True
    model.load_state_dict(new_state)
    if missing:
        print(f"warm-start: kept initialization for {sorted(missing)}")
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        if warm:
            print("optimizer state skipped: action/warp shapes changed")
        else:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except (ValueError, KeyError) as exc:
                print(f"optimizer state skipped: {type(exc).__name__}: {exc}")
    if curiosity is not None and "curiosity_state_dict" in ckpt:
        curiosity_missing = _partial_load(curiosity, ckpt["curiosity_state_dict"])
        if curiosity_missing:
            print(f"curiosity warm-start kept init for {sorted(curiosity_missing)}")
        if "curiosity_extra" in ckpt:
            curiosity.load_extra_state_dict(ckpt["curiosity_extra"])
    if curiosity_optimizer is not None and "curiosity_optimizer_state_dict" in ckpt:
        if warm:
            print("curiosity optimizer state skipped: action/warp shapes changed")
        else:
            try:
                curiosity_optimizer.load_state_dict(ckpt["curiosity_optimizer_state_dict"])
            except (ValueError, KeyError) as exc:
                print(f"curiosity optimizer state skipped: {type(exc).__name__}: {exc}")
    if curriculum is not None and "curriculum_state_dict" in ckpt:
        curriculum.load_state_dict(ckpt["curriculum_state_dict"])
    return ckpt


class RecurrentPPO:
    """Custom recurrent PPO trainer for ``DoomActorCritic`` with optional curiosity."""

    def __init__(
        self,
        model: DoomActorCritic,
        config: PPOConfig | None = None,
        *,
        device: torch.device | str = "cpu",
        curiosity: IntrinsicCuriosity | None = None,
        curiosity_lr: float | None = None,
    ) -> None:
        self.model = model
        self.config = config or PPOConfig()
        self.device = torch.device(device)
        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.lr,
            eps=self.config.adam_eps,
        )

        self.curiosity = curiosity
        self.curiosity_optimizer: torch.optim.Optimizer | None = None
        if self.curiosity is not None:
            self.curiosity.to(self.device)
            self.curiosity_optimizer = torch.optim.Adam(
                self.curiosity.parameters(),
                lr=curiosity_lr if curiosity_lr is not None else self.config.lr,
                eps=self.config.adam_eps,
            )

    def _encode(self, raw_obs: dict[str, Any]) -> dict[str, torch.Tensor]:
        return encode_obs(raw_obs, device=self.device, include_depth=self.model.use_depth)

    def _compute_truncation_bootstrap(
        self,
        infos: list[dict[str, Any]],
        truncated_only: np.ndarray,
        hidden_after_step: RecurrentState,
    ) -> torch.Tensor:
        """Estimate V(final_observation) for time-limit truncated envs."""
        batch = len(infos)
        boot = torch.zeros(batch, dtype=torch.float32, device=self.device)
        indices = np.flatnonzero(truncated_only)
        if indices.size == 0:
            return boot

        final_obs_list = []
        valid_indices = []
        for idx in indices:
            fin = infos[int(idx)].get("final_observation")
            if fin is not None:
                final_obs_list.append(fin)
                valid_indices.append(int(idx))
        if not valid_indices:
            return boot

        batched_fin: dict[str, Any] = {
            "vitals": np.stack([o["vitals"] for o in final_obs_list], axis=0),
            "rays": {
                "distance": np.stack([o["rays"]["distance"] for o in final_obs_list], axis=0),
                "hit_type": np.stack([o["rays"]["hit_type"] for o in final_obs_list], axis=0),
            },
            "visible_entities": {
                "features": np.stack([o["visible_entities"]["features"] for o in final_obs_list], axis=0),
                "entity_type": np.stack([o["visible_entities"]["entity_type"] for o in final_obs_list], axis=0),
                "mask": np.stack([o["visible_entities"]["mask"] for o in final_obs_list], axis=0),
            },
        }
        if self.model.use_depth:
            batched_fin["depth"] = np.stack([o["depth"] for o in final_obs_list], axis=0)

        with torch.no_grad():
            enc_fin = self._encode(batched_fin)
            h_sel = _select_hidden(hidden_after_step, valid_indices)
            _, val_fin, _ = self.model(enc_fin, hidden=h_sel)
        boot[valid_indices] = val_fin
        return boot

    def collect_rollout(
        self,
        vec_env: Any,
        obs: dict[str, Any],
        hidden: RecurrentState,
        episode_start: torch.Tensor,
        buffer: RolloutBuffer,
    ) -> tuple[dict[str, Any], RecurrentState, torch.Tensor, dict[str, Any]]:
        """Collect ``config.rollout_steps`` across ``vec_env`` into ``buffer``."""
        buffer.reset()
        self.model.eval()
        if self.curiosity is not None:
            self.curiosity.eval()

        ep_returns = np.zeros(vec_env.num_envs, dtype=np.float64)
        ep_lengths = np.zeros(vec_env.num_envs, dtype=np.int64)
        ep_intrinsic = np.zeros(vec_env.num_envs, dtype=np.float64)
        ep_components: list[dict[str, float]] = [dict() for _ in range(vec_env.num_envs)]
        completed_returns: list[float] = []
        completed_lengths: list[int] = []
        completed_intrinsic: list[float] = []
        completed_components: list[dict[str, float]] = []
        moved_steps = 0
        attack_steps = 0
        exits = 0
        deaths = 0

        cur_obs = obs
        cur_enc_obs = self._encode(cur_obs)
        cur_hidden = hidden
        cur_ep_start = episode_start
        last_buttons = torch.zeros((vec_env.num_envs, 9), dtype=torch.float32)

        for _ in range(self.config.rollout_steps):
            with torch.no_grad():
                logits, value, next_hidden = self.model(
                    cur_enc_obs,
                    hidden=cur_hidden,
                    done=cur_ep_start,
                )
                dist = Categorical(logits=logits)
                action = dist.sample()
                log_prob = dist.log_prob(action)

            action_np = action.cpu().numpy()
            attack_steps += int(np.isin(action_np, _ATTACK_ACTION_IDS).sum())
            buttons = macro_to_buttons(action_np)
            next_obs, rewards, terms, truncs, infos = vec_env.step(buttons)
            done_after = np.logical_or(terms, truncs)
            trunc_only = np.logical_and(truncs, np.logical_not(terms))
            boot_vals = self._compute_truncation_bootstrap(infos, trunc_only, next_hidden)
            next_enc_obs = self._encode(next_obs)

            moved_mask = np.asarray(
                [bool(info.get("moved", True)) for info in infos], dtype=np.float32
            )
            if self.curiosity is not None:
                done_t = torch.as_tensor(done_after, dtype=torch.bool, device=self.device)
                int_rew = self.curiosity.compute_intrinsic_reward(
                    cur_enc_obs, next_enc_obs, action, done_t
                )
                # Turning in place changes every ego-centric ray and would otherwise
                # farm novelty forever. Pay curiosity only when the player moved.
                int_rew = int_rew * torch.as_tensor(
                    moved_mask, dtype=torch.float32, device=self.device
                )
                total_rew = (
                    self.curiosity.config.ext_coef * torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
                    + int_rew
                ).cpu()
            else:
                int_rew = None
                total_rew = rewards

            hidden_entering = _mask_hidden(cur_hidden, cur_ep_start)
            buffer.add(
                encoded_obs=cur_enc_obs,
                hidden_in=hidden_entering,
                episode_start=cur_ep_start,
                action=action,
                log_prob=log_prob,
                value=value,
                reward=total_rew,
                intrinsic_reward=int_rew,
                done_after=done_after,
                truncated_after=trunc_only,
                bootstrap_value=boot_vals,
                prev_buttons=last_buttons,
            )

            # Track extrinsic episode returns and per-component sums for clean
            # curriculum/evaluation signals.
            ep_returns += rewards
            ep_lengths += 1
            if int_rew is not None:
                ep_intrinsic += int_rew.detach().cpu().numpy()
            for i, info in enumerate(infos):
                breakdown = info.get("reward_breakdown") or {}
                for key, val in breakdown.items():
                    if key == "moved":
                        continue
                    ep_components[i][key] = ep_components[i].get(key, 0.0) + float(val)
                moved_steps += int(bool(info.get("moved", True)))
            for i in range(vec_env.num_envs):
                if done_after[i]:
                    completed_returns.append(float(ep_returns[i]))
                    completed_lengths.append(int(ep_lengths[i]))
                    completed_intrinsic.append(float(ep_intrinsic[i]))
                    completed_components.append(dict(ep_components[i]))
                    fin_info = infos[i].get("final_info", infos[i])
                    if fin_info.get("exit_reached"):
                        exits += 1
                    elif terms[i]:
                        deaths += 1
                    ep_returns[i] = 0.0
                    ep_lengths[i] = 0
                    ep_intrinsic[i] = 0.0
                    ep_components[i] = {}
            last_buttons = torch.as_tensor(buttons, dtype=torch.float32)
            last_buttons[torch.as_tensor(done_after, dtype=torch.bool)] = 0.0

            cur_obs = next_obs
            cur_enc_obs = next_enc_obs
            cur_ep_start = torch.as_tensor(done_after, dtype=torch.bool, device=self.device)
            cur_hidden = _mask_hidden(next_hidden, cur_ep_start)

        component_keys = sorted({k for c in completed_components for k in c})
        component_return_means = (
            {
                key: float(np.mean([c.get(key, 0.0) for c in completed_components]))
                for key in component_keys
            }
            if completed_components
            else {}
        )
        stats = {
            "completed_returns": completed_returns,
            "completed_lengths": completed_lengths,
            "exits": exits,
            "deaths": deaths,
            "int_reward_mean": float(buffer.intrinsic_rewards.mean().item()),
            "intrinsic_return_mean": (
                float(np.mean(completed_intrinsic)) if completed_intrinsic else 0.0
            ),
            "component_return_means": component_return_means,
            "moved_fraction": moved_steps
            / max(1, self.config.rollout_steps * vec_env.num_envs),
            "attack_frac": attack_steps
            / max(1, self.config.rollout_steps * vec_env.num_envs),
        }
        return cur_obs, cur_hidden, cur_ep_start, stats

    def update(
        self,
        buffer: RolloutBuffer,
        next_obs: dict[str, Any],
        next_hidden: RecurrentState,
        next_episode_start: torch.Tensor,
        *,
        progress: float | None = None,
    ) -> dict[str, float]:
        """Run GAE + recurrent PPO epochs (and optional curiosity updates) over ``buffer``."""
        cfg = self.config
        if cfg.anneal_lr and progress is not None:
            # Keep a floor: short runs were ending at lr~5e-6 with policy_loss~0,
            # so the last third of the budget did nothing.
            frac = max(0.3, 1.0 - float(progress))
            for group in self.optimizer.param_groups:
                group["lr"] = cfg.lr * frac

        with torch.no_grad():
            self.model.eval()
            enc_next = self._encode(next_obs)
            _, next_value, _ = self.model(
                enc_next,
                hidden=next_hidden,
                done=next_episode_start,
            )
            advantages, returns = compute_gae(
                buffer.rewards,
                buffer.values,
                buffer.dones_after,
                next_value.cpu(),
                gamma=cfg.gamma,
                gae_lambda=cfg.gae_lambda,
                bootstrap_values=buffer.bootstrap_values,
                truncated_mask=buffer.truncated_after,
            )

        all_next_obs: dict[str, torch.Tensor] | None = None
        if self.curiosity is not None:
            all_next_obs = {
                k: torch.cat([buffer.obs[k][1:], enc_next[k].detach().cpu().unsqueeze(0)], dim=0)
                for k in ("rays", "vitals")
            }

        t_len, num_envs = buffer.rewards.shape
        envs_per_mb = max(1, num_envs // max(1, cfg.num_minibatches))
        chunk_len = max(1, min(cfg.chunk_len, t_len))
        chunk_starts = list(range(0, t_len, chunk_len))

        self.model.train()
        if self.curiosity is not None:
            self.curiosity.train()

        pg_losses: list[float] = []
        v_losses: list[float] = []
        entropies: list[float] = []
        approx_kls: list[float] = []
        clipfracs: list[float] = []
        grad_norms: list[float] = []
        rnd_losses: list[float] = []
        fwd_losses: list[float] = []
        inv_losses: list[float] = []
        inv_accs: list[float] = []

        stop_early = False
        for _ in range(cfg.update_epochs):
            env_perm = torch.randperm(num_envs)
            for mb_start in range(0, num_envs, envs_per_mb):
                mb_envs = env_perm[mb_start : mb_start + envs_per_mb]
                for t0 in chunk_starts:
                    t1 = min(t_len, t0 + chunk_len)
                    mb_obs = {k: v[t0:t1, mb_envs].to(self.device) for k, v in buffer.obs.items()}
                    mb_done = buffer.episode_starts[t0:t1, mb_envs].to(self.device)
                    mb_h0 = RecurrentState(
                        gru=buffer.hiddens[t0, mb_envs].unsqueeze(0).to(self.device),
                        spatial=buffer.spatial_hiddens[t0, mb_envs].to(self.device),
                    )
                    mb_actions = buffer.actions[t0:t1, mb_envs].to(self.device)
                    mb_old_logp = buffer.log_probs[t0:t1, mb_envs].to(self.device)
                    mb_old_val = buffer.values[t0:t1, mb_envs].to(self.device)
                    mb_adv = advantages[t0:t1, mb_envs].to(self.device)
                    mb_ret = returns[t0:t1, mb_envs].to(self.device)

                    if cfg.normalize_advantages and mb_adv.numel() > 1:
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std(unbiased=False) + 1e-8)

                    mb_prev = buffer.prev_buttons[t0:t1, mb_envs].to(self.device)
                    logits, new_val, _ = self.model(
                        mb_obs, hidden=mb_h0, done=mb_done, prev_buttons=mb_prev
                    )
                    dist = Categorical(logits=logits)
                    new_logp = dist.log_prob(mb_actions)
                    entropy = dist.entropy().mean()

                    log_ratio = new_logp - mb_old_logp
                    ratio = log_ratio.exp()

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean()
                        clipfrac = ((ratio - 1.0).abs() > cfg.clip_coef).to(torch.float32).mean()

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    if cfg.clip_vloss:
                        v_unclipped = (new_val - mb_ret) ** 2
                        v_clipped = mb_old_val + torch.clamp(
                            new_val - mb_old_val, -cfg.clip_coef, cfg.clip_coef
                        )
                        v_loss = 0.5 * torch.max(v_unclipped, (v_clipped - mb_ret) ** 2).mean()
                    else:
                        v_loss = 0.5 * ((new_val - mb_ret) ** 2).mean()

                    loss = pg_loss - cfg.ent_coef * entropy + cfg.vf_coef * v_loss

                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                    self.optimizer.step()

                    if self.curiosity is not None and self.curiosity_optimizer is not None and all_next_obs is not None:
                        c_len = (t1 - t0) * mb_envs.numel()
                        flat_t = {
                            k: mb_obs[k].reshape(c_len, *mb_obs[k].shape[2:])
                            for k in ("rays", "vitals")
                        }
                        flat_tp1 = {
                            k: all_next_obs[k][t0:t1, mb_envs].to(self.device).reshape(c_len, *mb_obs[k].shape[2:])
                            for k in ("rays", "vitals")
                        }
                        flat_act = mb_actions.reshape(c_len)
                        flat_done = buffer.dones_after[t0:t1, mb_envs].to(self.device).reshape(c_len)

                        aux_loss, aux_metrics = self.curiosity.compute_losses(
                            flat_t, flat_tp1, flat_act, flat_done
                        )
                        self.curiosity_optimizer.zero_grad(set_to_none=True)
                        aux_loss.backward()
                        nn.utils.clip_grad_norm_(self.curiosity.parameters(), cfg.max_grad_norm)
                        self.curiosity_optimizer.step()

                        rnd_losses.append(aux_metrics["rnd_loss"])
                        fwd_losses.append(aux_metrics["forward_loss"])
                        inv_losses.append(aux_metrics["inverse_loss"])
                        inv_accs.append(aux_metrics["inv_acc"])

                    pg_losses.append(float(pg_loss.detach()))
                    v_losses.append(float(v_loss.detach()))
                    entropies.append(float(entropy.detach()))
                    approx_kls.append(float(approx_kl.detach()))
                    clipfracs.append(float(clipfrac.detach()))
                    grad_norms.append(float(grad_norm) if not math.isnan(float(grad_norm)) else 0.0)

                    if cfg.target_kl is not None and float(approx_kl) > cfg.target_kl:
                        stop_early = True
                        break
                if stop_early:
                    break
            if stop_early:
                break

        out = {
            "policy_loss": float(np.mean(pg_losses)),
            "value_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(entropies)),
            "approx_kl": float(np.mean(approx_kls)),
            "clipfrac": float(np.mean(clipfracs)),
            "grad_norm": float(np.mean(grad_norms)),
            "explained_variance": _explained_variance(buffer.values, returns),
            "lr": float(self.optimizer.param_groups[0]["lr"]),
            "int_reward_mean": float(buffer.intrinsic_rewards.mean().item()),
        }
        if rnd_losses:
            out["rnd_loss"] = float(np.mean(rnd_losses))
            out["forward_loss"] = float(np.mean(fwd_losses))
            out["inverse_loss"] = float(np.mean(inv_losses))
            out["inv_acc"] = float(np.mean(inv_accs))
        return out
