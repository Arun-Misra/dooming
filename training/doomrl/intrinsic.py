"""Intrinsic curiosity modules: RND + forward/inverse dynamics with running normalisation.

Training-only module: never imported by ``submission/``. Computes normalised
novelty bonuses from encoded observations and trains auxiliary dynamics/RND
predictors alongside PPO.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import NUM_MACRO_ACTIONS
from .obs import NUM_RAY_HIT_TYPES, VITALS_DIM


@dataclass(slots=True)
class IntrinsicConfig:
    """Hyperparameters for RND + forward/inverse curiosity."""

    feature_dim: int = 128
    rnd_embed_dim: int = 128
    hidden_dim: int = 192
    num_actions: int = NUM_MACRO_ACTIONS
    int_coef: float = 0.02
    int_coef_final: float = 0.005
    ext_coef: float = 1.0
    rnd_weight: float = 0.5
    forward_weight: float = 0.5
    rnd_loss_coef: float = 1.0
    forward_loss_coef: float = 1.0
    inverse_loss_coef: float = 1.0
    normalize_intrinsic: bool = True
    clip_intrinsic: float = 5.0


class RunningMeanStd:
    """Tracks scalar running mean and variance using parallel Chan/Welford updates."""

    def __init__(self, epsilon: float = 1e-4) -> None:
        self.mean = 0.0
        self.var = 1.0
        self.count = float(epsilon)

    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        flat = x.detach().to(torch.float64).reshape(-1)
        batch_count = float(flat.numel())
        batch_mean = float(flat.mean().item())
        batch_var = float(flat.var(unbiased=False).item()) if batch_count > 1 else 0.0

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = max(1e-8, m2 / tot_count)
        self.count = tot_count

    @property
    def std(self) -> float:
        return max(1e-4, self.var ** 0.5)

    def state_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.mean = float(state["mean"])
        self.var = float(state["var"])
        self.count = float(state["count"])


class _StateEncoder(nn.Module):
    """Lightweight circular-ray + vitals encoder for RND and dynamics curiosity."""

    def __init__(self, out_dim: int, hidden_dim: int) -> None:
        super().__init__()
        in_ch = 1 + NUM_RAY_HIT_TYPES
        self.ray_conv = nn.Sequential(
            nn.Conv1d(in_ch, 24, kernel_size=5, stride=2, padding=2, padding_mode="circular"),
            nn.ReLU(),
            nn.Conv1d(24, 32, kernel_size=3, stride=2, padding=1, padding_mode="circular"),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.net = nn.Sequential(
            nn.Linear(32 * 16 + VITALS_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        ray_feat = self.ray_conv(obs["rays"])
        x = torch.cat([ray_feat, obs["vitals"]], dim=-1)
        return self.net(x)


class RNDModule(nn.Module):
    """Random Network Distillation target (frozen) and predictor."""

    def __init__(self, embed_dim: int = 128, hidden_dim: int = 192) -> None:
        super().__init__()
        self.target = _StateEncoder(embed_dim, hidden_dim)
        for param in self.target.parameters():
            param.requires_grad_(False)
        self.target.eval()

        self.predictor = nn.Sequential(
            _StateEncoder(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            target_feat = self.target(obs)
        pred_feat = self.predictor(obs)
        per_sample_err = 0.5 * ((pred_feat - target_feat) ** 2).mean(dim=-1)
        return per_sample_err, per_sample_err.mean()


class DynamicsCuriosityModule(nn.Module):
    """Inverse-action and forward-dynamics curiosity heads (ICM-style)."""

    def __init__(
        self,
        feature_dim: int = 128,
        hidden_dim: int = 192,
        num_actions: int = NUM_MACRO_ACTIONS,
    ) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.encoder = _StateEncoder(feature_dim, hidden_dim)
        self.inverse_head = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )
        self.forward_head = nn.Sequential(
            nn.Linear(feature_dim + num_actions, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(
        self,
        obs_t: dict[str, torch.Tensor],
        obs_tp1: dict[str, torch.Tensor],
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute per-sample forward error, inverse logits, and target next features."""
        phi_t = self.encoder(obs_t)
        phi_tp1 = self.encoder(obs_tp1)

        inv_logits = self.inverse_head(torch.cat([phi_t, phi_tp1], dim=-1))
        act_onehot = F.one_hot(actions.to(torch.int64), num_classes=self.num_actions).to(phi_t.dtype)
        pred_phi_tp1 = self.forward_head(torch.cat([phi_t.detach(), act_onehot], dim=-1))
        fwd_err = 0.5 * ((pred_phi_tp1 - phi_tp1.detach()) ** 2).mean(dim=-1)
        return fwd_err, inv_logits, phi_tp1


class IntrinsicCuriosity(nn.Module):
    """Combined RND + forward/inverse dynamics curiosity with normalised rewards."""

    def __init__(self, config: IntrinsicConfig | None = None) -> None:
        super().__init__()
        self.config = config or IntrinsicConfig()
        cfg = self.config
        self.rnd = RNDModule(embed_dim=cfg.rnd_embed_dim, hidden_dim=cfg.hidden_dim)
        self.dynamics = DynamicsCuriosityModule(
            feature_dim=cfg.feature_dim,
            hidden_dim=cfg.hidden_dim,
            num_actions=cfg.num_actions,
        )
        self.rms = RunningMeanStd()

    def set_int_coef(self, value: float) -> None:
        """Set the current intrinsic coefficient (used by the linear anneal)."""
        self.config.int_coef = max(0.0, float(value))

    @torch.no_grad()
    def compute_intrinsic_reward(
        self,
        obs_t: dict[str, torch.Tensor],
        obs_tp1: dict[str, torch.Tensor],
        actions: torch.Tensor,
        dones_after: torch.Tensor,
    ) -> torch.Tensor:
        """Compute normalised intrinsic reward for transitions ``(obs_t, a_t) -> obs_tp1``."""
        cfg = self.config
        valid = (~dones_after.bool()).to(torch.float32)

        rnd_err, _ = self.rnd(obs_tp1)
        fwd_err, _, _ = self.dynamics(obs_t, obs_tp1, actions)
        raw = (cfg.rnd_weight * rnd_err + cfg.forward_weight * fwd_err) * valid

        if cfg.normalize_intrinsic:
            valid_vals = raw[valid > 0.5]
            if valid_vals.numel() > 0:
                self.rms.update(valid_vals)
            normed = raw / self.rms.std
        else:
            normed = raw

        if cfg.clip_intrinsic > 0:
            normed = torch.clamp(normed, 0.0, cfg.clip_intrinsic)
        return cfg.int_coef * normed * valid

    def compute_losses(
        self,
        obs_t: dict[str, torch.Tensor],
        obs_tp1: dict[str, torch.Tensor],
        actions: torch.Tensor,
        dones_after: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute auxiliary RND, forward-dynamics, and inverse-action losses."""
        cfg = self.config
        valid_mask = ~dones_after.bool()
        valid_f = valid_mask.to(torch.float32)
        denom = valid_f.sum().clamp(min=1.0)

        rnd_err, _ = self.rnd(obs_tp1)
        rnd_loss = (rnd_err * valid_f).sum() / denom

        fwd_err, inv_logits, _ = self.dynamics(obs_t, obs_tp1, actions)
        fwd_loss = (fwd_err * valid_f).sum() / denom

        ce_per = F.cross_entropy(inv_logits, actions.to(torch.int64), reduction="none")
        inv_loss = (ce_per * valid_f).sum() / denom

        with torch.no_grad():
            preds = inv_logits.argmax(dim=-1)
            inv_acc = (((preds == actions).to(torch.float32)) * valid_f).sum() / denom

        total_loss = (
            cfg.rnd_loss_coef * rnd_loss
            + cfg.forward_loss_coef * fwd_loss
            + cfg.inverse_loss_coef * inv_loss
        )
        metrics = {
            "rnd_loss": float(rnd_loss.detach()),
            "forward_loss": float(fwd_loss.detach()),
            "inverse_loss": float(inv_loss.detach()),
            "inv_acc": float(inv_acc.detach()),
        }
        return total_loss, metrics

    def extra_state_dict(self) -> dict[str, Any]:
        return {"rms": self.rms.state_dict()}

    def load_extra_state_dict(self, state: dict[str, Any]) -> None:
        if "rms" in state:
            self.rms.load_state_dict(state["rms"])
