"""Flow MILE for flow-matching-policy actors.

This module implements a flow-matching analogue of MILE. It mirrors the diffusion-policy
``modeling_diffusion_mile.py`` implementation but scores actions with the conditional
flow-matching objective instead of the diffusion denoising objective as a log-probability
proxy:

    ell_theta(a, s) = - E_{t, x0} || u_target - v_theta(x_t, t, s) ||^2

where ``x0 ~ N(0, I)``, ``t ~ U(0, 1)``, the OT interpolant is
``x_t = (1 - (1 - sigma_min) t) x0 + t a``, and the target velocity is
``u_target = a - (1 - sigma_min) x0``.

For online intervention samples, an optional flag uses p(nu=1 | s, a_h) with the observed
human action. For online no-intervention samples, the human action is latent, so it uses
MILE's marginal p(nu=1 | s), estimated by Monte Carlo samples from the trainable policy.
"""

from __future__ import annotations

import copy
import math
from typing import Optional, Union

import numpy as np
import torch
import torch.nn.functional as F

from robometer_policy_learning.algorithms.modeling_algorithm import BaseAlgorithm
from robometer_policy_learning.algorithms.flow_mile.configuration_flow_mile import FlowMILEConfig
from robometer_policy_learning.algorithms.dp.modeling_dp import EMAModel
from robometer_policy_learning.algorithms.flow_matching.modeling_flow import FlowMatchingActor
from robometer_policy_learning.modules.base import BaseActor
from robometer_policy_learning.algorithms.mile.modeling_mile import (
    aggregate_probit_diagnostics,
    normal_cdf,
    probit_cdf_diagnostics,
    proximal_score_loss,
)


EPS = 1e-4


def _flow_matching_target(
    actor: FlowMatchingActor,
    actions: torch.Tensor,
    noise: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw one conditional flow-matching sample for ``actions`` ``[B, H, A]``.

    Returns ``(x_t, t, target)`` where ``x0 ~ N(0, I)``, ``t ~ U(0, 1)`` per-sample,
    ``x_t = (1 - (1 - sigma_min) t) x0 + t * actions`` is the OT interpolant, and
    ``target = actions - (1 - sigma_min) x0`` is the (constant) target velocity. ``t`` is
    returned as ``[B]`` for the network's time embedding. ``noise=(x0, t)`` reuses a pre-drawn pair
    instead (common random numbers across actors, see ``shared_score_noise``).
    """
    sigma_min = float(actor.sigma_min)
    batch_size = actions.shape[0]
    if noise is None:
        x0 = torch.randn_like(actions)
        t = torch.rand(batch_size, device=actions.device)
    else:
        x0, t = noise
    t_expand = t.view(batch_size, *([1] * (actions.dim() - 1)))
    x_t = (1.0 - (1.0 - sigma_min) * t_expand) * x0 + t_expand * actions
    target = actions - (1.0 - sigma_min) * x0
    return x_t, t, target


# Per-transition info key (bool) the HITL loop sets on label-0 steps within the pre-takeover window.
PRE_INTERVENTION_INFO_KEY = "pre_intervention"


def _normal_pdf(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


class FlowMILE(BaseAlgorithm):
    """MILE for FlowMatchingActor policies using flow-matching-loss proxies.

    Required config fields are intentionally aligned with the existing MILE / DiffusionMILE
    configs:

    * actor: FlowMatchingActor
    * buffer, batch_size, learning_starts, num_updates_per_train_step
    * monte_carlo_samples, intervention_cost, probit_scale, lambda_intervention
    * condition_intervention_on_action, actor_optimizer_lr
    * actor_optimizer_eps, actor_optimizer_weight_decay

    Optional fields:

    * score_monte_carlo_samples: number of flow-matching samples used to estimate ell(a,s)
    * reference_relative_score: use ell_{theta,0} = loss_0 - loss_theta instead of -loss_theta
    * anchor_loss_weight: coefficient for matching the online velocity field to the frozen rollout
      velocity field on actions sampled from the rollout policy
    * anchor_monte_carlo_samples: number of action chunks sampled from the frozen rollout policy (per
      state) that the anchor loss matches velocity fields on
    * nonintervention_marginal: "training" (MILE: label-0 marginal over pi_theta) or "rollout" (over the
      stored sibling robot actions of the policy that produced the logged robot action)
    * detach_rollout_marginal: with the "rollout" marginal, stop-gradient through the sibling scores so
      the label-0 preference only raises the logged robot action's score
    * normalize_score_gaps: standardize the probit score gap by an EMA running mean/std before
      applying probit_scale / intervention_cost (with score_gap_ema_decay, score_gap_norm_eps,
      score_gap_std_min, score_gap_clip)
    * use_ema, ema_decay: maintain an EMA deployment actor, as in Flow Matching
    * actor_optimizer_betas: AdamW betas
    * obs_noise_std, action_noise_std, clip_grad_norm
    """

    def __init__(self, config: FlowMILEConfig):
        super().__init__(config)
        self.config = config

        online_actor = config.actor
        if online_actor is None:
            raise ValueError("A FlowMatchingActor is required for FlowMILE")
        if not isinstance(online_actor, FlowMatchingActor):
            raise TypeError(
                f"FlowMILE requires a FlowMatchingActor, got {type(online_actor).__name__}."
            )

        self.device = next(online_actor.parameters()).device
        self.online_actor = online_actor.to(self.device)
        self.horizon = int(self.online_actor.horizon)
        self.sigma_min = float(self.online_actor.sigma_min)

        # A flow-pretrained actor is typically saved as the frozen EMA deployment copy
        # (requires_grad=False). Re-enable gradients so the online actor is actually trainable;
        # otherwise total_loss has no grad_fn and backward() fails. The EMA copy built below is
        # frozen explicitly, so it stays frozen regardless.
        for p in self.online_actor.parameters():
            p.requires_grad_(True)

        # EMA weights are optional; training always updates online_actor.
        self.use_ema = config.use_ema
        if self.use_ema:
            self.actor = copy.deepcopy(self.online_actor).to(self.device)
            for p in self.actor.parameters():
                p.requires_grad_(False)
            self.ema = EMAModel(self.actor, decay=config.ema_decay)
            self.component_names = ["actor", "online_actor", "actor_optimizer"]
        else:
            self.actor = self.online_actor
            self.ema = None
            self.component_names = ["actor", "actor_optimizer"]

        self.buffer = config.buffer
        self.rollout_policy: Optional[FlowMatchingActor] = None
        self._last_probit_diagnostics = {}  # CDF-input stats from the latest _compute_intervention_probs
        self._last_score_diagnostics = {}   # raw score means (rollout baseline / observed human) from it

        self.batch_size = config.batch_size
        self.learning_starts = config.learning_starts
        self.monte_carlo_samples = int(config.monte_carlo_samples)
        # Euler steps for MC action sampling; None => use the actor's own num_inference_steps.
        self.mc_num_inference_steps = (
            int(config.mc_num_inference_steps) if config.mc_num_inference_steps is not None else None
        )
        self.score_monte_carlo_samples = int(config.score_monte_carlo_samples)
        self.intervention_cost = float(config.intervention_cost)
        self.probit_scale = float(config.probit_scale)
        self.expected_rollout_score_weight = float(config.expected_rollout_score_weight)
        self.lambda_intervention = float(config.lambda_intervention)
        self.condition_intervention_on_action = bool(
            config.condition_intervention_on_action
        )
        self.condition_nonintervention_on_robot = bool(
            config.condition_nonintervention_on_robot
        )
        self.reference_relative_score = bool(config.reference_relative_score)
        self.shared_score_noise = bool(getattr(config, "shared_score_noise", False))
        self.pre_intervention_window = int(getattr(config, "pre_intervention_window", 0))
        # Per-row label-0/label-1 stats from the latest _compute_intervention_probs (diagnostics only).
        self._last_row_stats = {}
        # Collection-time rollout-sample pool for the probit baseline (see config + precompute_rollout_samples).
        # When enabled, each state's baseline negatives are drawn from a frozen pool stored on the
        # transition's info dict (under self.stored_rollout_key) at its collection round, rather than
        # sampled fresh from the current (drifted) rollout policy every step.
        self.use_stored_rollout_samples = bool(config.use_stored_rollout_samples)
        self.stored_rollout_pool_size = int(config.stored_rollout_pool_size)
        self.stored_rollout_key = "rollout_samples"
        # rollout_policy = pi_0 for the whole run; pools are drawn from the per-round collection policy
        # passed to precompute_rollout_samples (see config). Read by the HITL loop.
        self.fixed_initial_rollout_policy = bool(config.fixed_initial_rollout_policy)
        if self.fixed_initial_rollout_policy and not self.use_stored_rollout_samples:
            raise ValueError(
                "fixed_initial_rollout_policy=true requires use_stored_rollout_samples=true: without "
                "collection-time pools the probit baseline would be sampled from the initial policy even "
                "for data collected by later policies."
            )
        # Source of the label-0 marginal's action samples (see config): the trained policy, or the stored
        # pool of the policy that produced the logged robot action.
        self.nonintervention_marginal = str(config.nonintervention_marginal).lower()
        if self.nonintervention_marginal not in ("training", "rollout"):
            raise ValueError(
                f"nonintervention_marginal must be 'training' or 'rollout', got {config.nonintervention_marginal!r}."
            )
        if self.nonintervention_marginal == "rollout":
            missing = [
                name for name, on in (
                    ("condition_nonintervention_on_robot", self.condition_nonintervention_on_robot),
                    ("use_stored_rollout_samples", self.use_stored_rollout_samples),
                ) if not on
            ]
            if missing:
                raise ValueError(
                    "nonintervention_marginal='rollout' requires " + " and ".join(f"{m}=true" for m in missing)
                    + ": the sibling robot actions are compared against the logged robot action, and must come "
                    "from the stored pool of the policy that produced it."
                )
        # Stop-gradient through the label-0 sibling scores (rollout marginal only; see config).
        self.detach_rollout_marginal = bool(getattr(config, "detach_rollout_marginal", False))
        if self.detach_rollout_marginal and self.nonintervention_marginal != "rollout":
            print(
                "FlowMILE: WARNING detach_rollout_marginal=true has no effect unless "
                "nonintervention_marginal='rollout'."
            )
        # Fraction of the last batch's probit baseline that used stored (vs fresh fallback) samples.
        self._last_stored_sample_frac = float("nan")
        self.anchor_loss_weight = float(config.anchor_loss_weight)
        self.anchor_monte_carlo_samples = int(config.anchor_monte_carlo_samples)
        self.proximal_loss_weight = float(config.proximal_loss_weight)
        # Proximal-loss scalar + per-component diagnostics from the latest _compute_intervention_probs
        # (softplus penalty on the rollout and human scores); kept on self so train_step can add /
        # log them without re-scoring.
        self._last_proximal_loss = torch.zeros((), device=self.device)
        self._last_proximal_diagnostics = {}

        # Optional running-stats standardization of the probit score gap.
        self._init_score_gap_normalization()

        if self.anchor_monte_carlo_samples < 1:
            raise ValueError(
                f"anchor_monte_carlo_samples must be >= 1, got {self.anchor_monte_carlo_samples}"
            )

        # if not 0.0 <= self.lambda_intervention <= 1.0:
        #     raise ValueError(
        #         f"lambda_intervention must be in [0, 1], got {self.lambda_intervention}"
        #     )

        self.actor_optimizer = torch.optim.AdamW(
            self.online_actor.parameters(),
            lr=config.actor_optimizer_lr,
            betas=config.actor_optimizer_betas,
            eps=config.actor_optimizer_eps,
            weight_decay=config.actor_optimizer_weight_decay,
        )

        print("FlowMILE: actor=FlowMatchingActor")
        print(f"FlowMILE: horizon={self.horizon}, action_dim={self.online_actor.action_dim}")
        print(f"FlowMILE: sigma_min={self.sigma_min}")
        print(f"FlowMILE: monte_carlo_samples={self.monte_carlo_samples}")
        print(f"FlowMILE: mc_num_inference_steps={self.mc_num_inference_steps} (None => actor default)")
        print(f"FlowMILE: score_monte_carlo_samples={self.score_monte_carlo_samples}")
        print(f"FlowMILE: probit_scale={self.probit_scale}")
        print(f"FlowMILE: expected_rollout_score_weight={self.expected_rollout_score_weight}")
        print(f"FlowMILE: intervention_cost={self.intervention_cost}")
        print(f"FlowMILE: lambda_intervention={self.lambda_intervention}")
        print(f"FlowMILE: condition_intervention_on_action={self.condition_intervention_on_action}")
        print(f"FlowMILE: condition_nonintervention_on_robot={self.condition_nonintervention_on_robot}")
        print(f"FlowMILE: nonintervention_marginal={self.nonintervention_marginal}")
        print(f"FlowMILE: detach_rollout_marginal={self.detach_rollout_marginal}")
        print(f"FlowMILE: reference_relative_score={self.reference_relative_score}")
        print(f"FlowMILE: shared_score_noise={self.shared_score_noise}")
        print(f"FlowMILE: pre_intervention_window={self.pre_intervention_window}")
        print(f"FlowMILE: use_stored_rollout_samples={self.use_stored_rollout_samples}")
        if self.use_stored_rollout_samples:
            print(f"FlowMILE: stored_rollout_pool_size={self.stored_rollout_pool_size}")
            print(f"FlowMILE: fixed_initial_rollout_policy={self.fixed_initial_rollout_policy}")
        print(f"FlowMILE: anchor_loss_weight={self.anchor_loss_weight}")
        print(f"FlowMILE: anchor_monte_carlo_samples={self.anchor_monte_carlo_samples}")
        print(f"FlowMILE: proximal_loss_weight={self.proximal_loss_weight}")
        print(f"FlowMILE: normalize_score_gaps={self.normalize_score_gaps}")
        if self.normalize_score_gaps:
            print(
                f"FlowMILE: score_gap_ema_decay={self.score_gap_ema_decay}, "
                f"score_gap_std_min={self.score_gap_std_min}, score_gap_clip={self.score_gap_clip}"
            )
        print(f"FlowMILE: use_ema={self.use_ema}")

    def _init_score_gap_normalization(self):
        self.normalize_score_gaps = bool(self.config.normalize_score_gaps)
        self.score_gap_ema_decay = float(self.config.score_gap_ema_decay)
        self.score_gap_norm_eps = float(self.config.score_gap_norm_eps)
        self.score_gap_std_min = float(self.config.score_gap_std_min)
        self.score_gap_clip = float(self.config.score_gap_clip)

        self.score_gap_stats_initialized = False
        self.score_gap_mean = torch.zeros((), device=self.device)
        self.score_gap_var = torch.ones((), device=self.device)

    @torch.no_grad()
    def _update_score_gap_stats(self, gaps: torch.Tensor):
        if not self.normalize_score_gaps:
            return

        gaps = gaps.detach().reshape(-1)
        if gaps.numel() == 0:
            return

        batch_mean = gaps.mean()
        batch_var = gaps.var(unbiased=False).clamp_min(self.score_gap_norm_eps)

        if not self.score_gap_stats_initialized:
            self.score_gap_mean.copy_(batch_mean)
            self.score_gap_var.copy_(batch_var)
            self.score_gap_stats_initialized = True
        else:
            d = self.score_gap_ema_decay
            self.score_gap_mean.mul_(d).add_(batch_mean, alpha=1.0 - d)
            self.score_gap_var.mul_(d).add_(batch_var, alpha=1.0 - d)

    def _normalize_score_gap(self, gap: torch.Tensor) -> torch.Tensor:
        if not self.normalize_score_gaps:
            return gap

        std = torch.sqrt(self.score_gap_var.detach() + self.score_gap_norm_eps)
        std = std.clamp_min(self.score_gap_std_min)

        gap = (gap - self.score_gap_mean.detach()) / std

        if self.score_gap_clip > 0:
            gap = gap.clamp(-self.score_gap_clip, self.score_gap_clip)

        return gap

    def set_rollout_policy(self, rollout_policy: BaseActor):
        """Set the frozen rollout policy / mental model for MILE."""
        if not isinstance(rollout_policy, FlowMatchingActor):
            raise TypeError(
                f"FlowMILE requires a FlowMatchingActor rollout_policy, got {type(rollout_policy).__name__}."
            )
        self.rollout_policy = rollout_policy.to(self.device)
        self.rollout_policy.eval()
        for param in self.rollout_policy.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def precompute_rollout_samples(
        self, buffer, batch_size: int = 128, pool_policy: Optional[FlowMatchingActor] = None
    ) -> int:
        """Store a frozen pool of rollout-policy action chunks on transitions that lack one.

        ``pool_policy`` is the policy the pools are sampled from; None => ``self.rollout_policy``. With
        ``fixed_initial_rollout_policy`` the two differ: rollout_policy stays pi_0 while the caller
        passes the round's actual collection policy here (it should already be in eval mode).

        For each transition in ``buffer`` WITHOUT ``self.stored_rollout_key`` in its info dict, draws
        ``stored_rollout_pool_size`` action chunks from the pool policy for that
        transition's observation and writes them (normalized action space, ``[N, H, A]`` float32) to
        ``transition.info[self.stored_rollout_key]``. Transitions that already carry a pool are
        skipped, so in the iterative HITL loop each state keeps the samples written the round it was
        collected: calling this right after ``set_rollout_policy`` (which snapshots the round's
        collection policy) pins every state's probit-baseline negatives to the policy that produced
        it, rather than to a later policy already trained to imitate the recorded human corrections.

        The stored obs is already in the policy's space (the collector normalizes low-dim keys before
        storing), and ``_sample_policy_actions`` returns normalized chunks, so the stored samples are
        directly consumable by ``_score_stacked_actions`` with no renormalization. Obs are batched via
        the buffer's own collation so they match the training-time ``batch['obs']`` exactly.

        Returns the number of transitions newly populated.
        """
        if pool_policy is None:
            pool_policy = self.rollout_policy
        if pool_policy is None:
            raise RuntimeError(
                "precompute_rollout_samples requires a frozen rollout_policy (or an explicit pool_policy). "
                "Call set_rollout_policy() first."
            )
        key = self.stored_rollout_key
        transitions = [t for t in buffer.get_all_transitions() if t is not None]
        pending = [t for t in transitions if not (t.info is not None and key in t.info)]
        if not pending:
            return 0

        n_pool = self.stored_rollout_pool_size
        written = 0
        for start in range(0, len(pending), batch_size):
            mini = pending[start : start + batch_size]
            # Reuse the buffer's own collation so obs matches the training-time batch exactly.
            batched = buffer._convert_batch_to_tensors(buffer._batch_transitions(mini), device=self.device)
            obs = batched["obs"]
            pool = self._sample_policy_actions(pool_policy, obs, n_pool)  # [N, b, H, A]
            # -> [b, N, H, A] on CPU so the stored copies do not pin GPU memory.
            pool = pool.permute(1, 0, 2, 3).contiguous().to("cpu", torch.float32).numpy()
            for t, p in zip(mini, pool):
                if t.info is None:
                    t.info = {}
                t.info[key] = p
                written += 1
        return written

    def _gather_stored_rollout_samples(
        self, obs: Union[dict, torch.Tensor], batch: dict, rows: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Probit-baseline chunks ``[K, B, H, A]`` from the stored collection-time pools.

        For each needed batch row (``rows``, a ``[B]`` bool mask; None => all) whose transition carries a
        stored pool (written by :meth:`precompute_rollout_samples`), randomly draw
        ``K = monte_carlo_samples`` chunks from that ``[N, H, A]`` pool (without replacement when
        ``N >= K``, else with replacement). Needed rows without a pool are sampled fresh from the frozen
        rollout policy, so a fully pooled batch costs no ODE sampling at all. Rows outside ``rows`` (the
        offline rows the probit skips) are left as zeros and never sampled. Records the pooled fraction
        of the needed rows for logging.
        """
        info = batch.get("info")
        K = self.monte_carlo_samples
        key = self.stored_rollout_key
        if isinstance(info, (list, tuple)):
            pools = [d.get(key) if isinstance(d, dict) else None for d in info]
        else:
            pools = []
        B = len(pools)
        if B == 0:  # no per-row info to read pools from: everything is sampled fresh
            self._last_stored_sample_frac = 0.0
            return self._sample_policy_actions(self.rollout_policy, obs, K)

        needed = [True] * B if rows is None else [bool(r) for r in rows.tolist()]
        out_rows = []
        for pool, need in zip(pools, needed, strict=True):
            if not need:
                out_rows.append(torch.zeros(K, self.horizon, self.online_actor.action_dim, device=self.device))
                continue
            if pool is None:
                out_rows.append(None)
                continue
            pool = torch.as_tensor(np.asarray(pool, dtype=np.float32), device=self.device)  # [N, H, A]
            n_pool = pool.shape[0]
            if n_pool >= K:
                idx = torch.randperm(n_pool, device=self.device)[:K]  # K distinct draws
            else:
                idx = torch.randint(n_pool, (K,), device=self.device)  # with replacement
            out_rows.append(pool[idx])
        missing = [b for b, r in enumerate(out_rows) if r is None]
        if missing:
            mask = torch.zeros(B, dtype=torch.bool, device=self.device)
            mask[missing] = True
            fresh = self._sample_policy_actions(self.rollout_policy, self._index_obs(obs, mask), K)  # [K, M, H, A]
            for j, b in enumerate(missing):
                out_rows[b] = fresh[:, j]
        n_needed = sum(needed)
        self._last_stored_sample_frac = (n_needed - len(missing)) / n_needed if n_needed else float("nan")
        return torch.stack(out_rows, dim=1)  # [K, B, H, A]

    def _prepare_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Coerce buffer actions into ``(B, horizon, action_dim)``."""
        if actions.dim() == 2:
            actions = actions.unsqueeze(1)
        elif actions.dim() != 3:
            raise ValueError(f"Unexpected action shape for FlowMILE: {tuple(actions.shape)}")
        return actions.float()

    def _extract_interventions(self, batch: dict) -> torch.Tensor:
        """Return intervention labels ``[B]``: 0=no intervention, 1=intervention, 2=offline."""
        info = batch.get("info", None)

        for container in (info, batch):
            if isinstance(container, dict) and "intervention" in container:
                return torch.as_tensor(
                    container["intervention"], dtype=torch.float32, device=self.device
                ).view(-1)

        if isinstance(info, (list, tuple, np.ndarray)):
            try:
                values = [float(np.asarray(d["intervention"]).reshape(-1)[0]) for d in info]
            except (KeyError, TypeError, IndexError) as e:
                raise KeyError(
                    "FlowMILE expects an 'intervention' label in every transition's info dict "
                    "(0 = online no-intervention, 1 = online intervention, 2 = offline)."
                ) from e
            return torch.tensor(values, dtype=torch.float32, device=self.device).view(-1)

        raise KeyError(
            "FlowMILE could not find intervention labels. Expected batch['info'] to contain "
            "per-transition dictionaries with an 'intervention' key."
        )

    @staticmethod
    def _flatten_score_shape(scores: torch.Tensor) -> torch.Tensor:
        """Reduce any non-batch dimensions by mean, returning [B]."""
        if scores.dim() > 1:
            return scores.reshape(scores.shape[0], -1).mean(dim=-1)
        return scores.reshape(-1)

    def _sample_policy_actions(self, policy: FlowMatchingActor, obs: Union[dict, torch.Tensor], num_samples: int) -> torch.Tensor:
        """Sample ``num_samples`` action chunks from a flow-matching policy.

        Uses :meth:`FlowMatchingActor.sample_actions_batch` to draw all ``num_samples`` chunks in a
        single batched Euler-integration pass (one obs encode + one ODE loop over a ``K*B`` batch)
        instead of a Python loop, so the Monte Carlo samples are parallelized on the GPU. The Euler
        step count is ``mc_num_inference_steps`` when set, else the actor's own num_inference_steps.

        Returns:
            Tensor ``[K, B, horizon, action_dim]`` in normalized action space.
        """
        with torch.no_grad():
            return policy.sample_actions_batch(
                obs, int(num_samples), num_inference_steps=self.mc_num_inference_steps
            )

    def _flow_losses_with_cond(
        self,
        actor: FlowMatchingActor,
        global_cond: torch.Tensor,
        actions: torch.Tensor,
        noise: Optional[list] = None,
    ) -> torch.Tensor:
        """Per-row flow-matching loss using a PRECOMPUTED global conditioning.

        ``actions`` ``[N, horizon, action_dim]`` and ``global_cond`` ``[N, cond]`` share the leading
        batch dim ``N`` (``N`` may be ``K*B`` for stacked scoring). The obs encode is done by the
        caller so it is not repeated per Monte Carlo sample / per stacked sample. Returns ``[N]``.
        ``noise`` (from :meth:`_draw_score_noise`) pins the ``(x0, t)`` draws; None => fresh draws.
        """
        actions = self._prepare_actions(actions)
        if noise is None:
            noise = [None] * self.score_monte_carlo_samples

        losses = []
        for nz in noise:
            x_t, t, target = _flow_matching_target(actor, actions, noise=nz)
            v_pred = actor.predict_velocity(x_t, t, global_cond)
            per_element = (v_pred - target).pow(2)
            losses.append(self._flatten_score_shape(per_element))

        return torch.stack(losses, dim=0).mean(dim=0)

    def _draw_score_noise(self, actions: torch.Tensor) -> Optional[list]:
        """``score_monte_carlo_samples`` ``(x0, t)`` pairs for ``actions``, or None when not shared.

        Only used with ``shared_score_noise`` + ``reference_relative_score``, so the online and the
        reference loss in ``ell = loss_0 - loss_theta`` see identical noise and their shared part cancels.
        """
        if not (self.shared_score_noise and self.reference_relative_score):
            return None
        actions = self._prepare_actions(actions)
        return [
            (torch.randn_like(actions), torch.rand(actions.shape[0], device=actions.device))
            for _ in range(self.score_monte_carlo_samples)
        ]

    def _flow_losses(
        self,
        actor: FlowMatchingActor,
        obs: Union[dict, torch.Tensor],
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Return per-sample flow-matching losses for observed actions.

        Args:
            actor: FlowMatchingActor to score with.
            obs: batch observations.
            actions: ``[B, horizon, action_dim]`` normalized actions.

        Returns:
            Tensor ``[B]``. Lower is better.
        """
        return self._flow_losses_with_cond(actor, actor.encode_obs(obs), actions)

    def _action_scores(
        self,
        obs: Union[dict, torch.Tensor],
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Flow-matching log-prob proxy ell(a,s), returning ``[B]``.

        Plain score:
            ell_theta(a,s) = - flow_loss_theta(a,s)

        Reference-relative score, if enabled:
            ell_{theta,0}(a,s) = flow_loss_0(a,s) - flow_loss_theta(a,s)

        The reference-relative variant is positive when the online actor's velocity field fits the
        action better than the frozen rollout policy/reference.
        """
        if not self.reference_relative_score:
            return -self._flow_losses(self.online_actor, obs, actions)

        if self.rollout_policy is None:
            raise RuntimeError("reference_relative_score=True requires a frozen rollout_policy.")
        noise = self._draw_score_noise(actions)
        theta_loss = self._flow_losses_with_cond(self.online_actor, self.online_actor.encode_obs(obs), actions, noise)
        with torch.no_grad():
            ref_loss = self._flow_losses_with_cond(
                self.rollout_policy, self.rollout_policy.encode_obs(obs), actions, noise
            )
        return ref_loss - theta_loss

    def _score_stacked_actions(
        self,
        obs: Union[dict, torch.Tensor],
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Score stacked actions ``[K, B, horizon, action_dim]`` -> ``[K, B]`` in one batched pass.

        Flattens the ``K`` samples into a ``[K*B]`` batch, encodes obs ONCE per actor (tiled across
        ``K``), and runs a single velocity forward pass per actor instead of a ``K``-length Python
        loop that re-encoded obs every iteration. Mirrors :meth:`_action_scores` (plain or
        reference-relative score) but vectorized over the ``K`` Monte Carlo samples.
        """
        if actions.dim() != 4:
            raise ValueError(f"Expected stacked actions [K, B, H, A], got {tuple(actions.shape)}")
        K, B = actions.shape[0], actions.shape[1]
        flat = actions.reshape(K * B, *actions.shape[2:])  # row (k*B + b) -> sample k, obs b

        # encode_obs(obs) is [B, cond]; .repeat(K, 1) tiles the whole obs block K times, so row
        # (k*B + b) is conditioned on obs b — matching the reshape order above.
        online_cond = self.online_actor.encode_obs(obs).repeat(K, 1)  # [K*B, cond]
        noise = self._draw_score_noise(flat)  # None unless shared_score_noise
        theta_loss = self._flow_losses_with_cond(self.online_actor, online_cond, flat, noise)  # [K*B]
        if not self.reference_relative_score:
            return (-theta_loss).reshape(K, B)

        if self.rollout_policy is None:
            raise RuntimeError("reference_relative_score=True requires a frozen rollout_policy.")
        with torch.no_grad():
            ref_cond = self.rollout_policy.encode_obs(obs).repeat(K, 1)
            ref_loss = self._flow_losses_with_cond(self.rollout_policy, ref_cond, flat, noise)
        return (ref_loss - theta_loss).reshape(K, B)

    def _compute_anchor_loss(
        self,
        obs: Union[dict, torch.Tensor],
        rollout_samples: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Anchor online actor to frozen rollout policy on actions sampled from the frozen policy.

        We draw fresh action chunks from the frozen rollout policy on the *full* batch of states 
        and match the online velocity field to the frozen field there:

            E_{s~D, a0~pi_0(.|s), t, x0}
                || v_theta(a0_t,t,s) - v_0(a0_t,t,s) ||^2

        This directly pins the online actor's score of rollout-like actions to the frozen policy's.
        Without it, the online actor's flow-matching score of rollout samples (rollout_score_mean)
        drifts down, which inflates the MILE intervention probability even when the human score is
        roughly stationary.

        ``rollout_samples`` ``[J, B, H, A]`` (>= anchor_monte_carlo_samples) lets the caller pass
        chunks already drawn from the frozen rollout policy this step (e.g. the probit's MC samples)
        so the (expensive) ODE sampling is not repeated; the first ``anchor_monte_carlo_samples`` are
        used. When None, fresh chunks are sampled here.
        """
        if self.anchor_loss_weight <= 0.0:
            return torch.zeros((), device=self.device)

        if self.rollout_policy is None:
            raise RuntimeError("anchor_loss_weight > 0 requires a frozen rollout_policy.")

        n = self.anchor_monte_carlo_samples
        if rollout_samples is not None and rollout_samples.shape[0] >= n:
            rollout_samples = rollout_samples[:n]
        else:
            rollout_samples = self._sample_policy_actions(self.rollout_policy, obs, n)  # [n, B, H, A]

        # Encode obs once per actor; the conditioning is reused across the K sampled action chunks.
        online_global_cond = self.online_actor.encode_obs(obs)
        with torch.no_grad():
            ref_global_cond = self.rollout_policy.encode_obs(obs)

        anchor_losses = []
        for k in range(rollout_samples.shape[0]):
            sampled_actions = self._prepare_actions(rollout_samples[k]).float()
            x_t, t, _ = _flow_matching_target(self.online_actor, sampled_actions)

            online_pred = self.online_actor.predict_velocity(x_t, t, online_global_cond)
            with torch.no_grad():
                ref_pred = self.rollout_policy.predict_velocity(x_t, t, ref_global_cond)

            anchor_losses.append(F.mse_loss(online_pred, ref_pred))

        return torch.stack(anchor_losses).mean()

    def _finalize_proximal_loss(self, proximal_terms: dict):
        """Combine per-term proximal penalties into the stored scalar + diagnostics.

        ``proximal_terms`` maps a component name (``rollout`` / ``training`` / ``observed``) to its
        scalar :func:`proximal_score_loss` value. The components are summed into
        ``self._last_proximal_loss`` (added to the total loss in ``train_step``) and their floats are
        stored in ``self._last_proximal_diagnostics`` for logging. A no-op zero scalar when empty.
        """
        if proximal_terms:
            self._last_proximal_loss = sum(proximal_terms.values())
            self._last_proximal_diagnostics = {
                f"proximal_loss_{name}": float(value.item()) for name, value in proximal_terms.items()
            }
        else:
            self._last_proximal_loss = torch.zeros((), device=self.device)
            self._last_proximal_diagnostics = {}

    def _compute_intervention_probs(
        self,
        obs: Union[dict, torch.Tensor],
        actions: Optional[torch.Tensor] = None,
        interventions: Optional[torch.Tensor] = None,
        rollout_samples: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """MILE intervention probabilities ``[B]``, computed on the online (label-0/1) rows only.

        Offline (label-2) rows never enter the intervention BCE, so nothing of the probit is computed for
        them: no baseline, no marginal, and they are left out of the score-gap normalization stats, the
        probit diagnostics and the proximal penalty. Their entries are NaN. With ``interventions=None``
        every row is treated as online. See :meth:`_compute_intervention_probs_on_rows` for the model.
        """
        if self.rollout_policy is None:
            raise RuntimeError(
                "FlowMILE requires a frozen rollout_policy. Call set_rollout_policy() before training."
            )
        if interventions is None:
            return self._compute_intervention_probs_on_rows(obs, actions, interventions, rollout_samples)
        rows = interventions < 1.5
        if rows.all():  # online-only batch: no reindexing
            return self._compute_intervention_probs_on_rows(obs, actions, interventions, rollout_samples)

        probs = torch.full(interventions.shape, float("nan"), device=self.device)
        if not rows.any():
            self._last_score_diagnostics = {}
            self._last_probit_diagnostics = {}
            self._last_row_stats = {}
            self._finalize_proximal_loss({})
            return probs
        probs[rows] = self._compute_intervention_probs_on_rows(
            self._index_obs(obs, rows),
            None if actions is None else actions[rows],
            interventions[rows],
            None if rollout_samples is None else rollout_samples[:, rows],
        )
        # Re-index the per-row diagnostics to the full batch (offline rows stay NaN).
        for k, v in list(self._last_row_stats.items()):
            full = torch.full(interventions.shape, float("nan"), device=self.device)
            full[rows] = v
            self._last_row_stats[k] = full
        return probs

    def _compute_intervention_probs_on_rows(
        self,
        obs: Union[dict, torch.Tensor],
        actions: Optional[torch.Tensor] = None,
        interventions: Optional[torch.Tensor] = None,
        rollout_samples: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute MILE intervention probabilities for flow-matching actors on the given (online) rows.

        No-intervention uses the marginal:
            p(nu=1|s) = E_{a~pi_theta} Phi(beta(ell(a,s) - E_{a0~pi0}ell(a0,s)) - c)

        If ``condition_intervention_on_action`` is true, online intervention samples use:
            p(nu=1|s,a_h) = Phi(beta(ell(a_h,s) - E_{a0~pi0}ell(a0,s)) - c)

        If ``condition_nonintervention_on_robot`` is true, the baseline E_{a0~pi0}ell(a0,s) is
        replaced by the logged robot action's score ell(a_logged,s) on non-intervention (label-0)
        transitions (label-1 keeps the sampled baseline); the sampled chunks of label-0 rows are then
        never scored.

        If additionally ``nonintervention_marginal == 'rollout'``, the label-0 marginal samples come from
        the state's stored pool (sibling actions of the policy that produced a_r) instead of pi_theta:
            p(nu=1|s,a_r) = E_{a~pool(s)} Phi(beta(ell(a,s) - w ell(a_r,s)) - c)

        ``rollout_samples`` ``[K, B, H, A]`` lets the caller pass baseline chunks already drawn this
        step (fresh, or from the stored pools) so the ODE sampling is not repeated; when None they are
        sampled here, for the sampled-baseline rows only.
        """
        # Optionally replace the sampled rollout baseline E_{a0~pi0} ell(a0,s) with the score of the
        # actual LOGGED robot action on non-intervention (label-0) transitions. This conditions the
        # "robot did fine" baseline on what the robot actually did (the analogue of
        # condition_intervention_on_action for the robot term) instead of marginalizing over sampled
        # rollout chunks. Only label-0 entries use it; label-1/2 keep the sampled baseline.
        robot_mask = None
        if self.condition_nonintervention_on_robot:
            if actions is None or interventions is None:
                raise ValueError(
                    "condition_nonintervention_on_robot=True requires actions and interventions."
                )
            robot_mask = interventions < 0.5

        # Rows that use the sampled baseline (None => all). Label-0 rows with a robot-action baseline
        # are excluded up front: their sampled chunks would only be scored to be overwritten, and the
        # scoring passes (with grad) are a large share of a train step.
        sampled_mask = None if robot_mask is None else ~robot_mask
        sampled_obs = obs if sampled_mask is None else self._index_obs(obs, sampled_mask)

        # nonintervention_marginal='rollout': label-0 rows score their stored sibling robot chunks as the
        # marginal samples. Taken here, before the baseline slicing below drops those rows (their pool
        # chunks are gathered either way; with the default 'training' they go unused).
        pool_marginal_samples = None
        if self.nonintervention_marginal == "rollout" and robot_mask.any():
            if rollout_samples is None:
                raise ValueError(
                    "nonintervention_marginal='rollout' needs the stored-pool chunks passed as rollout_samples "
                    "(train_step gathers them with use_stored_rollout_samples=True)."
                )
            pool_marginal_samples = rollout_samples[:, robot_mask]  # [K, B_r, H, A]

        # Robot/mental-model expectation under frozen rollout policy, on the sampled-baseline rows.
        sampled_baseline = None
        if sampled_mask is None or sampled_mask.any():
            if rollout_samples is None:
                rollout_samples = self._sample_policy_actions(
                    self.rollout_policy,
                    sampled_obs,
                    self.monte_carlo_samples,
                )  # [K, B_s, H, A]
            elif sampled_mask is not None:
                rollout_samples = rollout_samples[:, sampled_mask]  # [K, B, H, A] -> [K, B_s, H, A]
            rollout_scores = self._score_stacked_actions(sampled_obs, rollout_samples)  # [K, B_s]
            sampled_baseline = rollout_scores.mean(dim=0)  # [B_s]

        # Per-row diagnostics (detached, NaN where undefined): "w" = the effective BC weight the probit
        # BCE puts on the row's own action (d BCE / d ell, see below); "rank_acc" = fraction of label-0
        # siblings the accepted robot action outscores.
        n_rows = interventions.shape[0] if interventions is not None else None
        row_w = None if n_rows is None else torch.full((n_rows,), float("nan"), device=self.device)
        row_rank = None if n_rows is None else torch.full((n_rows,), float("nan"), device=self.device)

        # Debug: raw (pre-probit) score means. The sampled rollout baseline E_{a0~pi0} ell(a0,s) is
        # averaged over the rows that use it (label 1 only, when conditioning label 0 on the robot
        # action); the observed human-correction score is added below when it is computed.
        self._last_score_diagnostics = {}
        if sampled_baseline is not None:
            self._last_score_diagnostics["expected_rollout_score_mean"] = float(sampled_baseline.mean().item())

        if robot_mask is None:
            expected_rollout_score = sampled_baseline  # [B]
        else:
            expected_rollout_score = torch.zeros(robot_mask.shape[0], device=self.device)  # [B]
            if sampled_baseline is not None:
                expected_rollout_score[sampled_mask] = sampled_baseline
            if robot_mask.any():
                robot_scores = self._action_scores(
                    self._index_obs(obs, robot_mask), self._prepare_actions(actions)[robot_mask]
                )  # [B_r]
                self._last_score_diagnostics["nonintervention_robot_score_mean"] = float(
                    robot_scores.mean().item()
                )
                expected_rollout_score[robot_mask] = robot_scores

        # Proximal regularizer
        compute_proximal = self.proximal_loss_weight > 0.0
        proximal_terms = {}

        # Proximal on the baseline term of the probit difference (post robot-substitution).
        if compute_proximal:
            proximal_terms["rollout"] = proximal_score_loss(expected_rollout_score)

        # Original MILE marginal over the trainable policy.
        # The expectation is over the trainable policy.  Even when EMA is enabled, use
        # online_actor here; EMA is only for deployment/evaluation.  sample_actions() itself
        # is no_grad in FlowMatchingActor, so gradients flow only through the score evaluation below.
        # With nonintervention_marginal='rollout', label-0 rows use their stored sibling robot chunks
        # instead (fixed samples, so their gradient is exact), and the trainable policy is sampled only
        # for the remaining (label-1) rows.
        if pool_marginal_samples is None:
            training_samples = self._sample_policy_actions(
                self.online_actor,
                obs,
                self.monte_carlo_samples,
            )
            marginal_scores = self._score_stacked_actions(obs, training_samples)  # [K, B]
        else:
            train_rows = ~robot_mask
            marginal_scores = torch.zeros(self.monte_carlo_samples, robot_mask.shape[0], device=self.device)
            if train_rows.any():
                train_obs = self._index_obs(obs, train_rows)
                training_samples = self._sample_policy_actions(self.online_actor, train_obs, self.monte_carlo_samples)
                marginal_scores[:, train_rows] = self._score_stacked_actions(train_obs, training_samples)
            # detach_rollout_marginal: the siblings are i.i.d. with a_r, so the only way to widen the gap
            # through them is to fit the policy's own mode worse (unbounded); score them without grad so
            # the label-0 preference moves the policy toward a_r instead. Also skips their backward pass.
            with torch.set_grad_enabled(torch.is_grad_enabled() and not self.detach_rollout_marginal):
                pool_scores = self._score_stacked_actions(self._index_obs(obs, robot_mask), pool_marginal_samples)
            marginal_scores[:, robot_mask] = pool_scores  # [K, B_r]
            self._last_score_diagnostics["rollout_marginal_score_mean"] = float(pool_scores.mean().item())

        # Proximal on the marginal term of the probit difference (whichever source its samples come from).
        if compute_proximal:
            proximal_terms["training"] = proximal_score_loss(marginal_scores)

        probit_diff_marginal = marginal_scores - self.expected_rollout_score_weight * expected_rollout_score.unsqueeze(0)  # [K, B]

        # Optionally standardize the score gap by its EMA running mean/std before the probit, so
        # probit_scale / intervention_cost are decoupled from the absolute (drifting) scale of the
        # flow-matching score. Stats are updated from (and only from) this marginal gap; the affine
        # transform keeps gradients flowing through the numerator (mean/std are detached).
        self._update_score_gap_stats(probit_diff_marginal)
        normalized_diff_marginal = self._normalize_score_gap(probit_diff_marginal)
        probit_arg_marginal = self.probit_scale * normalized_diff_marginal - self.intervention_cost

        # Record CDF-input diagnostics: the RAW (pre-normalization) gap vs the argument actually fed
        # to Φ, so probit_scale / intervention_cost can be tuned to keep the argument within ~[-3, 3].
        self._last_probit_diagnostics = probit_cdf_diagnostics(probit_diff_marginal, probit_arg_marginal)

        intervention_probs = normal_cdf(probit_arg_marginal).mean(dim=0)  # [B]

        # Label-0 rows with the rollout marginal: BCE = -log(1 - p0), p0 = mean_k Phi(z_k) with
        # z_k = beta (ell(a_k) - ell(a_r)) - c, so d BCE / d ell(a_r) = -beta mean_k phi(z_k) / (1 - p0):
        # weighted BC on a_r with weight w0 (exact for normalize_score_gaps=false; else also / std).
        if pool_marginal_samples is not None and row_w is not None:
            with torch.no_grad():
                z0 = probit_arg_marginal[:, robot_mask].detach()  # [K, B_r]
                p0 = intervention_probs[robot_mask].detach().clamp(EPS, 1.0 - EPS)
                row_w[robot_mask] = self.probit_scale * _normal_pdf(z0).mean(dim=0) / (1.0 - p0)
                row_rank[robot_mask] = (
                    marginal_scores[:, robot_mask].detach() < expected_rollout_score[robot_mask].detach().unsqueeze(0)
                ).float().mean(dim=0)

        if self.condition_intervention_on_action:
            if actions is None or interventions is None:
                raise ValueError(
                    "condition_intervention_on_action=True requires actions and interventions."
                )
            actions = self._prepare_actions(actions)
            observed_intervention_mask = (interventions > 0.5) & (interventions < 1.5)

            if observed_intervention_mask.any():
                observed_scores = self._action_scores(obs, actions)  # [B]
                # Proximal on the observed term of the probit difference, on the label-1
                # human-correction subset that actually replaces the marginal below.
                if compute_proximal:
                    proximal_terms["observed"] = proximal_score_loss(
                        observed_scores[observed_intervention_mask]
                    )
                # Debug: mean observed-action score on the human-correction (label-1) subset only.
                self._last_score_diagnostics["observed_human_score_mean"] = float(
                    observed_scores[observed_intervention_mask].mean().item()
                )
                # Standardize with the SAME running stats as the marginal (do not update them from
                # the observed gap) so both probit arguments live on the same scale.
                # observed_gap = observed_scores - expected_rollout_score.detach()
                # normalized_observed_gap = self._normalize_score_gap(observed_gap)                
                normalized_observed_gap = self._normalize_score_gap(observed_scores - self.expected_rollout_score_weight * expected_rollout_score)
                probit_arg_observed = self.probit_scale * normalized_observed_gap - self.intervention_cost
                observed_probs = normal_cdf(probit_arg_observed)
                intervention_probs = intervention_probs.clone()
                intervention_probs[observed_intervention_mask] = observed_probs[observed_intervention_mask]
                # Label 1: BCE = -log Phi(z1) => BC weight on a_h is beta phi(z1) / Phi(z1) (inverse Mills).
                if row_w is not None:
                    with torch.no_grad():
                        z1 = probit_arg_observed[observed_intervention_mask].detach()
                        row_w[observed_intervention_mask] = (
                            self.probit_scale * _normal_pdf(z1) / normal_cdf(z1).clamp_min(EPS)
                        )

        self._last_row_stats = {} if row_w is None else {"w": row_w, "rank_acc": row_rank}

        self._finalize_proximal_loss(proximal_terms)
        return intervention_probs.clamp(EPS, 1.0 - EPS)

    def _compute_actor_bc_loss(
        self,
        obs: Union[dict, torch.Tensor],
        actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Flow-matching behavior-cloning loss on intervention/offline actions.

        Returns:
            (loss, velocity_pred_mean)
        """
        if not mask.any():
            return torch.zeros((), device=self.device), torch.zeros((), device=self.device)

        selected_obs = self._index_obs(obs, mask)
        selected_actions = self._prepare_actions(actions[mask]).float()

        x_t, t, target = _flow_matching_target(self.online_actor, selected_actions)
        global_cond = self.online_actor.encode_obs(selected_obs)
        v_pred = self.online_actor.predict_velocity(x_t, t, global_cond)
        return F.mse_loss(v_pred, target), v_pred.mean()

    def _pre_intervention_mask(self, batch: dict, interventions: torch.Tensor) -> torch.Tensor:
        """``[B]`` bool: label-0 rows whose info carries the HITL loop's ``pre_intervention`` flag."""
        info = batch.get("info")
        if not isinstance(info, (list, tuple)) or len(info) != interventions.shape[0]:
            return torch.zeros_like(interventions, dtype=torch.bool)
        flags = [bool(d.get(PRE_INTERVENTION_INFO_KEY, False)) if isinstance(d, dict) else False for d in info]
        return torch.tensor(flags, dtype=torch.bool, device=interventions.device) & (interventions < 0.5)

    @staticmethod
    def _index_obs(obs: Union[dict, torch.Tensor], mask: torch.Tensor) -> Union[dict, torch.Tensor]:
        if isinstance(obs, dict):
            return {k: v[mask] for k, v in obs.items()}
        return obs[mask]

    def train_step(self, logging_prefix: str = "flow_mile", rollout_step: int = None) -> dict:
        """Perform one training step of flow-matching MILE."""
        if rollout_step is not None and rollout_step < self.learning_starts:
            return {}
        if self.rollout_policy is None:
            raise RuntimeError(
                "FlowMILE requires a frozen rollout_policy. Call set_rollout_policy() before training."
            )

        actor_losses = []
        intervention_losses = []
        anchor_losses = []
        proximal_losses = []
        # Per-term proximal components (score terms of the probit difference): baseline rollout,
        # marginal training-policy samples, observed human-correction (label-1) actions.
        proximal_rollout_losses = []
        proximal_training_losses = []
        proximal_observed_losses = []
        total_losses = []
        probit_diagnostics = []  # per-step CDF-input stats for probit_scale / intervention_cost tuning
        # Raw (pre-probit) score means for debugging: rollout baseline and observed human-correction
        # score straight out of _compute_intervention_probs (free — already computed for the probit).
        expected_rollout_score_means = []
        observed_human_score_means = []
        nonintervention_robot_score_means = []  # logged robot-action score on label-0 (when conditioning on it)
        rollout_marginal_score_means = []  # sibling robot-chunk score on label-0 (nonintervention_marginal='rollout')
        expert_action_means = []
        sample_mse_errors = []
        unnormalized_sample_mse_errors = []
        sample_mse_human_errors = []  # sampled vs human (label-1) actions only
        sample_mse_robot_errors = []  # sampled vs robot (label-0) actions only
        score_human_means = []
        score_non_intervention_means = []  # mean score of dataset label-0 (non-intervention) actions
        score_rollout_means = []
        velocity_pred_means = []
        # Per-class intervention probability, to detect a degenerate (base-rate-collapsed) probit:
        # a healthy probit has human(label 1) >> policy(label 0); if both sit near the dataset's
        # intervention rate, it is just predicting the prior and provides no per-state signal.
        iprob_policy_means = []  # mean p(nu=1|s) on label-0 (autonomous/policy) states
        iprob_human_means = []   # mean p(nu=1|s) on label-1 (human-correction) states
        # Fraction of the probit baseline that used stored collection-time pools (vs fresh fallback);
        # only meaningful when use_stored_rollout_samples=True.
        stored_sample_fracs = []
        # Pre-intervention diagnostics: effective BC weight, sibling-rank accuracy and p(nu=1) split
        # into label-0 rows inside / outside the pre-takeover window, plus label-1 rows.
        row_diag = {k: [] for k in (
            "w_policy", "w_pre", "w_human", "rank_acc_policy", "rank_acc_pre", "iprob_pre", "pre_frac",
        )}

        gradient_steps = int(self.config.num_updates_per_train_step)

        for _ in range(gradient_steps):
            batch = self.buffer.sample(self.batch_size, device=self.device)
            if not batch:
                print("Buffer is still empty. Skipping this training step")
                return {}

            obs = batch["obs"]
            actions = self._prepare_actions(batch["action"])
            if len(actions) == 0:
                print("Buffer is still empty. Skipping this training step")
                return {}

            interventions = self._extract_interventions(batch)
            action_mask = interventions > 0.5  # {1, 2}: human corrections + offline demos
            online_mask = interventions < 1.5  # {0, 1}: valid intervention labels
            policy_mask = interventions < 0.5  # {0}: non-intervention (robot/accepted)

            if self.config.obs_noise_std > 0:
                if isinstance(obs, dict):
                    obs = {k: v + torch.randn_like(v) * self.config.obs_noise_std for k, v in obs.items()}
                else:
                    obs = obs + torch.randn_like(obs) * self.config.obs_noise_std

            if self.config.action_noise_std > 0:
                actions = actions.clone()
                if action_mask.any():
                    actions[action_mask] = actions[action_mask] + torch.randn_like(actions[action_mask]) * self.config.action_noise_std

            # Fresh frozen rollout-policy chunks are an ODE integration per chunk, so draw only what this
            # step consumes. Without stored pools, the probit baseline needs all K = monte_carlo_samples
            # and the anchor loss / rollout-score diagnostic reuse them. With stored pools, the baseline
            # comes from the pools (fresh only for rows lacking one), so the fresh draw shrinks to the
            # anchor's anchor_monte_carlo_samples (none when the anchor is off; the diagnostic then
            # draws its own single chunk on logging steps).
            if self.use_stored_rollout_samples:
                # Only online rows: offline (label-2) rows are skipped by the probit.
                probit_rollout_samples = self._gather_stored_rollout_samples(
                    obs, batch, rows=online_mask
                )  # [K, B, H, A]
                rollout_samples = (
                    self._sample_policy_actions(self.rollout_policy, obs, self.anchor_monte_carlo_samples)
                    if self.anchor_loss_weight > 0.0
                    else None
                )  # [n_anchor, B, H, A] or None
            else:
                rollout_samples = self._sample_policy_actions(
                    self.rollout_policy, obs, self.monte_carlo_samples
                )  # [K, B, H, A]
                probit_rollout_samples = rollout_samples

            intervention_probs = self._compute_intervention_probs(
                obs=obs,
                actions=actions,
                interventions=interventions,
                rollout_samples=probit_rollout_samples,
            ).view_as(interventions)
            if self._last_probit_diagnostics:
                probit_diagnostics.append(self._last_probit_diagnostics)
            expected_rollout_score_means.append(
                self._last_score_diagnostics.get("expected_rollout_score_mean", np.nan)
            )
            observed_human_score_means.append(
                self._last_score_diagnostics.get("observed_human_score_mean", np.nan)
            )
            nonintervention_robot_score_means.append(
                self._last_score_diagnostics.get("nonintervention_robot_score_mean", np.nan)
            )
            rollout_marginal_score_means.append(
                self._last_score_diagnostics.get("rollout_marginal_score_mean", np.nan)
            )

            # Label-0 rows inside the pre-takeover window (flag written by the HITL loop) are dropped
            # from the BCE when pre_intervention_window > 0: "accepted" is a noisy label there.
            pre_mask = self._pre_intervention_mask(batch, interventions)
            bce_mask = online_mask & ~pre_mask if self.pre_intervention_window > 0 else online_mask
            if bce_mask.any():
                intervention_loss = F.binary_cross_entropy(
                    intervention_probs[bce_mask],
                    interventions[bce_mask],
                )
            else:
                intervention_loss = torch.zeros((), device=self.device)

            actor_loss, velocity_pred_mean = self._compute_actor_bc_loss(obs, actions, action_mask)
            anchor_loss = self._compute_anchor_loss(obs=obs, rollout_samples=rollout_samples)
            proximal_loss = self._last_proximal_loss
            total_loss = (
                actor_loss
                + self.lambda_intervention * intervention_loss
                + self.anchor_loss_weight * anchor_loss
                + self.proximal_loss_weight * proximal_loss
            )

            self.actor_optimizer.zero_grad()
            total_loss.backward()
            if self.config.clip_grad_norm and self.config.clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.online_actor.parameters(),
                    max_norm=self.config.clip_grad_norm,
                )
            self.actor_optimizer.step()

            if self.use_ema:
                self.ema.step(self.online_actor)

            self.step_counter += 1

            actor_losses.append(actor_loss.item())
            intervention_losses.append(intervention_loss.item())
            anchor_losses.append(anchor_loss.item())
            proximal_losses.append(proximal_loss.item())
            proximal_rollout_losses.append(self._last_proximal_diagnostics.get("proximal_loss_rollout", np.nan))
            proximal_training_losses.append(self._last_proximal_diagnostics.get("proximal_loss_training", np.nan))
            proximal_observed_losses.append(self._last_proximal_diagnostics.get("proximal_loss_observed", np.nan))
            total_losses.append(total_loss.item())
            velocity_pred_means.append(velocity_pred_mean.item() if isinstance(velocity_pred_mean, torch.Tensor) else float(velocity_pred_mean))

            # Per-class intervention prob (label 0 = policy, label 1 = human). NaN when a class is
            # absent from this batch; nan-aggregated below so it survives sparse batches.
            human_mask = (interventions > 0.5) & (interventions < 1.5)
            iprob = intervention_probs.detach()
            iprob_policy_means.append(iprob[policy_mask].mean().item() if policy_mask.any() else np.nan)
            iprob_human_means.append(iprob[human_mask].mean().item() if human_mask.any() else np.nan)
            if self.use_stored_rollout_samples:
                stored_sample_fracs.append(self._last_stored_sample_frac)
            nonpre_policy = policy_mask & ~pre_mask
            pre_policy = policy_mask & pre_mask
            row_diag["pre_frac"].append(pre_policy.float().sum().item() / max(policy_mask.sum().item(), 1))
            row_diag["iprob_pre"].append(iprob[pre_policy].mean().item() if pre_policy.any() else np.nan)
            rs = self._last_row_stats
            for name, mask in (("policy", nonpre_policy), ("pre", pre_policy), ("human", human_mask)):
                if "w" in rs and mask.any():
                    row_diag[f"w_{name}"].append(torch.nanmean(rs["w"][mask]).item())
                if f"rank_acc_{name}" in row_diag and "rank_acc" in rs and mask.any():
                    row_diag[f"rank_acc_{name}"].append(torch.nanmean(rs["rank_acc"][mask]).item())

            if action_mask.any():
                expert_action_means.append(actions[action_mask].mean().item())
            else:
                expert_action_means.append(np.nan)

            # Score diagnostics each cost extra flow-matching passes, so compute them only every
            # log_score_metrics_every gradient steps (the rollout-score reuses this step's fresh rollout
            # chunks when any were drawn; with stored pools and no anchor it samples one chunk itself).
            log_scores = (
                self.config.log_score_metrics_every > 0
                and self.step_counter % self.config.log_score_metrics_every == 0
            )
            if log_scores:
                with torch.no_grad():
                    if action_mask.any():
                        score_human_means.append(
                            self._action_scores(self._index_obs(obs, action_mask), actions[action_mask]).mean().item()
                        )
                    # Mean score of the non-intervention (label-0) dataset actions (robot/accepted).
                    if policy_mask.any():
                        score_non_intervention_means.append(
                            self._action_scores(self._index_obs(obs, policy_mask), actions[policy_mask]).mean().item()
                        )
                    diag_rollout = (
                        rollout_samples[0]
                        if rollout_samples is not None
                        else self._sample_policy_actions(self.rollout_policy, obs, 1)[0]
                    )
                    score_rollout_means.append(self._action_scores(obs, diag_rollout).mean().item())

            with torch.no_grad():
                if (
                    self.config.log_sample_metrics_every > 0
                    and self.step_counter % self.config.log_sample_metrics_every == 0
                ):
                    sampled = self.actor.sample_actions(obs)
                    sampled = self._prepare_actions(sampled)
                    if sampled.shape != actions.shape:
                        sampled = sampled.reshape(actions.shape)
                    sample_mse_errors.append(F.mse_loss(sampled, actions).item())
                    unnormalized_sample_mse_errors.append(
                        F.mse_loss(
                            self.actor.unnormalize_action(sampled),
                            self.actor.unnormalize_action(actions),
                        ).item()
                    )
                    # Per-class sample MSE: human (label-1) measures correction-fitting (should drop);
                    # robot (label-0) measures drift from the rollout policy (should stay small). The
                    # overall metric above averages both, so it can hide a real drop on the human subset.
                    per_sample_mse = (sampled - actions).pow(2).reshape(sampled.shape[0], -1).mean(dim=1)
                    if human_mask.any():
                        sample_mse_human_errors.append(per_sample_mse[human_mask].mean().item())
                    if policy_mask.any():
                        sample_mse_robot_errors.append(per_sample_mse[policy_mask].mean().item())

        metrics_dict = {
            "total_loss": float(np.mean(total_losses)),
            "actor_loss": float(np.mean(actor_losses)),
            "intervention_loss": float(np.mean(intervention_losses)),
            "anchor_loss": float(np.mean(anchor_losses)),
            "proximal_loss": float(np.mean(proximal_losses)),
            "proximal_loss_rollout": float(np.nanmean(proximal_rollout_losses)) if np.any(~np.isnan(proximal_rollout_losses)) else float("nan"),
            "proximal_loss_training": float(np.nanmean(proximal_training_losses)) if np.any(~np.isnan(proximal_training_losses)) else float("nan"),
            "proximal_loss_observed": float(np.nanmean(proximal_observed_losses)) if np.any(~np.isnan(proximal_observed_losses)) else float("nan"),
            "expert_action_mean": float(np.nanmean(expert_action_means)),
            "velocity_pred_mean": float(np.mean(velocity_pred_means)),
            "intervention_prob_mean": float(intervention_probs[online_mask].mean().item()) if online_mask.any() else float("nan"),
            # Per-class probit outputs: healthy => human_mean >> policy_mean; collapsed (base-rate)
            # => both ~ dataset intervention rate. The gap is the discrimination signal.
            "intervention_prob_policy_mean": float(np.nanmean(iprob_policy_means)) if np.any(~np.isnan(iprob_policy_means)) else float("nan"),
            "intervention_prob_human_mean": float(np.nanmean(iprob_human_means)) if np.any(~np.isnan(iprob_human_means)) else float("nan"),
            # Raw (pre-probit) score means straight from _compute_intervention_probs: the rollout
            # baseline E_{a0~pi0} ell(a0,s) and the observed human-correction action score ell(a_h,s).
            # observed_human_score_mean is NaN unless condition_intervention_on_action=True and the
            # batch contained label-1 human corrections. Offline (label-2) rows are never scored; with
            # condition_nonintervention_on_robot=True, expected_rollout_score_mean averages label-1 rows only.
            "expected_rollout_score_mean": float(np.nanmean(expected_rollout_score_means)) if np.any(~np.isnan(expected_rollout_score_means)) else float("nan"),
            "observed_human_score_mean": float(np.nanmean(observed_human_score_means)) if np.any(~np.isnan(observed_human_score_means)) else float("nan"),
            # Logged robot-action score on label-0 states, used as the baseline when
            # condition_nonintervention_on_robot=True (NaN otherwise / when no label-0 in the batch).
            "nonintervention_robot_score_mean": float(np.nanmean(nonintervention_robot_score_means)) if np.any(~np.isnan(nonintervention_robot_score_means)) else float("nan"),
            # nonintervention_marginal='rollout': mean score of the sibling robot chunks scored against the
            # logged robot action on label-0 states (NaN otherwise). Healthy => stays below
            # nonintervention_robot_score_mean, i.e. accepted actions score above their siblings.
            "rollout_marginal_score_mean": float(np.nanmean(rollout_marginal_score_means)) if np.any(~np.isnan(rollout_marginal_score_means)) else float("nan"),
        }
        # w_*: effective BC weight the probit BCE puts on the row's own action (x lambda_intervention for
        # the total-loss weight); policy = label-0 outside the pre-takeover window, pre = inside it.
        # rank_acc_*: fraction of sibling chunks the accepted robot action outscores (0.5 = no signal).
        for k, v in row_diag.items():
            if v and np.any(~np.isnan(v)):
                metrics_dict[k] = float(np.nanmean(v))
        # Fraction of the probit baseline that used stored collection-time pools (only when the option
        # is on), over the online rows the probit uses (offline rows are skipped); < 1.0 only when an
        # online transition has no pool (e.g. loaded from a file written without them).
        if stored_sample_fracs and np.any(~np.isnan(stored_sample_fracs)):
            metrics_dict["stored_rollout_sample_frac"] = float(np.nanmean(stored_sample_fracs))
        # Score diagnostics are computed only on logging steps (log_score_metrics_every), so add them
        # only when collected this train_step; otherwise they are simply skipped for this log.
        if score_human_means:
            metrics_dict["human_score_mean"] = float(np.nanmean(score_human_means))
        if score_non_intervention_means:
            metrics_dict["non_intervention_score_mean"] = float(np.nanmean(score_non_intervention_means))
        if score_rollout_means:
            metrics_dict["rollout_score_mean"] = float(np.nanmean(score_rollout_means))
        if sample_mse_errors:
            metrics_dict["sample_mse_error"] = float(np.mean(sample_mse_errors))
            metrics_dict["unnormalized_sample_mse_error"] = float(np.mean(unnormalized_sample_mse_errors))
            metrics_dict["sample_mse_error_human"] = float(np.mean(sample_mse_human_errors)) if sample_mse_human_errors else float("nan")
            metrics_dict["sample_mse_error_robot"] = float(np.mean(sample_mse_robot_errors)) if sample_mse_robot_errors else float("nan")

        # Probit CDF-input diagnostics: probit_diff_raw_* (unnormalized flow-matching-score gap) and
        # probit_cdf_arg_* (the value fed to Φ); keep cdf_arg within ~[-3, 3] when tuning.
        metrics_dict.update(aggregate_probit_diagnostics(probit_diagnostics))

        # Running score-gap normalization stats (only meaningful when normalize_score_gaps=True).
        if self.normalize_score_gaps and self.score_gap_stats_initialized:
            metrics_dict["score_gap_running_mean"] = float(self.score_gap_mean.item())
            metrics_dict["score_gap_running_std"] = float(
                torch.sqrt(self.score_gap_var + self.score_gap_norm_eps).item()
            )

        if self.logger is not None:
            self.logger.log(metrics_dict, step=self.step_counter, prefix=logging_prefix)

        return metrics_dict


# =====================================================================================
# Simulated-human intervention criteria (flow-matching-score analogues of the MILE ones)
# =====================================================================================
# These mirror the Gaussian helpers in ``algorithms/mile/modeling_mile.py`` and the diffusion ones
# in ``algorithms/diffusion_mile/modeling_diffusion_mile.py``, but score actions with the
# flow-matching loss proxy, so they work with FlowMatchingActor policies. They are inference-only
# (no grad) and plug into the HITL collector via ``hitl_utils.get_intervention_criteria`` (names
# "flow_mile" / "flow_mile_paired" / "flow_mile_window").


@torch.no_grad()
def _flow_score_under(
    policy: FlowMatchingActor,
    obs: Union[dict, torch.Tensor],
    actions: torch.Tensor,
    score_monte_carlo_samples: int = 1,
) -> torch.Tensor:
    """Flow-matching score proxy ``ell(a, s) = -E_{t,x0}|| u_target - v_policy(x_t,t,s) ||^2``.

    Inference-only counterpart of :meth:`FlowMILE._flow_losses`, returning the NEGATIVE loss so that
    higher => the action is more likely under ``policy``. ``actions`` may be ``[B, A]`` (single step)
    or ``[B, H, A]``; a single-step action is tiled across the policy's horizon so the conditional
    network always sees a full-length chunk. Returns ``[B]``.
    """
    if actions.dim() == 2:
        actions = actions.unsqueeze(1)
    if actions.shape[1] == 1 and policy.horizon > 1:
        actions = actions.repeat(1, policy.horizon, 1)
    actions = actions.float()
    batch_size = actions.shape[0]
    sigma_min = float(policy.sigma_min)

    global_cond = policy.encode_obs(obs)

    losses = []
    for _ in range(int(score_monte_carlo_samples)):
        x0 = torch.randn_like(actions)
        t = torch.rand(batch_size, device=actions.device)
        t_expand = t.view(batch_size, *([1] * (actions.dim() - 1)))
        x_t = (1.0 - (1.0 - sigma_min) * t_expand) * x0 + t_expand * actions
        target = actions - (1.0 - sigma_min) * x0
        v_pred = policy.predict_velocity(x_t, t, global_cond)
        per_element = (v_pred - target).pow(2)
        losses.append(per_element.reshape(batch_size, -1).mean(dim=-1))
    return -torch.stack(losses, dim=0).mean(dim=0)


@torch.no_grad()
def flow_mile_intervention_prob(
    judge_policy: FlowMatchingActor,
    other_policy: FlowMatchingActor,
    obs: Union[dict, torch.Tensor],
    num_samples: int = 8,
    score_monte_carlo_samples: int = 1,
    intervention_cost: float = 0.0,
    probit_scale: float = 1.0,
) -> torch.Tensor:
    """Flow-matching-score analogue of :func:`...mile.modeling_mile.mile_intervention_prob`.

        p = E_{a_j~judge}[ Phi( beta * (ell_judge(a_j, s) - E_{a_o~other}[ell_judge(a_o, s)]) - c ) ]

    where ``ell_judge`` is the judge's flow-matching-score proxy (higher => more likely under the
    judge). It is high when the *other* policy's actions fit the judge's velocity field poorly (i.e.
    the judge finds them unlikely). For a simulated human, pass ``judge=expert_policy`` and
    ``other=rollout_policy``. Both policies must be FlowMatchingActors. Returns a tensor ``[B]``
    (B inferred from ``obs``).

    NOTE: each sample is a full Euler ODE rollout, so this costs ``2 * num_samples`` action samplings
    per call. Keep ``num_samples`` modest (and prefer a low ``num_inference_steps`` flow actor) for
    interactive simulated rollouts.
    """
    if not isinstance(judge_policy, FlowMatchingActor) or not isinstance(other_policy, FlowMatchingActor):
        raise TypeError(
            "flow_mile_intervention_prob requires FlowMatchingActor judge/other policies, got "
            f"judge={type(judge_policy).__name__}, other={type(other_policy).__name__}."
        )

    # Judge scores the OTHER policy's samples (the expectation/baseline term).
    other_scores = [
        _flow_score_under(judge_policy, obs, other_policy.sample_actions(obs), score_monte_carlo_samples)
        for _ in range(num_samples)
    ]
    expected_score_other = torch.stack(other_scores, dim=0).mean(dim=0)  # [B]

    # Judge scores its OWN samples.
    self_scores = [
        _flow_score_under(judge_policy, obs, judge_policy.sample_actions(obs), score_monte_carlo_samples)
        for _ in range(num_samples)
    ]
    score_j_self = torch.stack(self_scores, dim=0)  # [K, B]

    probit_arg = probit_scale * (score_j_self - expected_score_other.unsqueeze(0)) - intervention_cost
    return normal_cdf(probit_arg).mean(dim=0).clamp(EPS, 1.0 - EPS)


def make_flow_mile_intervention_criteria(
    num_samples: int = 8,
    score_monte_carlo_samples: int = 1,
    intervention_cost: float = 0.0,
    probit_scale: float = 1.0,
    stochastic: bool = True,
    threshold: float = 0.5,
    **_,
):
    """Build a simulated-human criterion from FlowMILE's flow-matching-score probit.

    Mirrors :func:`...mile.modeling_mile.make_mile_intervention_criteria` but scores actions with the
    flow-matching loss proxy instead of Gaussian log-probs. Each step the expert (judge) computes
    ``p = flow_mile_intervention_prob(expert, rollout, obs)``; it intervenes with ``Bernoulli(p)``
    (``stochastic``) or when ``p > threshold``. On intervention the expert action is executed,
    otherwise the rollout action. Both the expert and the rollout policy must be FlowMatchingActors.
    Returns a function with the HITL criterion signature.
    """

    def criteria(obs, rollout_policy, expert_policy, rollout_action, expert_action,
                 rollout_chunk=None, expert_chunk=None):
        p = float(
            flow_mile_intervention_prob(
                expert_policy,
                rollout_policy,
                obs,
                num_samples=num_samples,
                score_monte_carlo_samples=score_monte_carlo_samples,
                intervention_cost=intervention_cost,
                probit_scale=probit_scale,
            ).reshape(-1)[0]
        )
        intervene = bool(np.random.random() < p) if stochastic else bool(p > threshold)
        return intervene, (expert_action if intervene else rollout_action)

    return criteria


@torch.no_grad()
def _action_score_under(
    policy: FlowMatchingActor,
    obs: Union[dict, torch.Tensor],
    env_action,
    score_monte_carlo_samples: int = 1,
) -> float:
    """Flow-matching score ``ell(a, s)`` for a single env-space action under a FlowMatchingActor.

    Maps the env-space action into the policy's normalized [-1, 1] space, tiles it across the
    policy's horizon (handled by :func:`_flow_score_under`), and returns the per-state score for the
    first env in the batch.
    """
    device = next(policy.parameters()).device
    a_norm = policy.normalize_action(torch.as_tensor(np.asarray(env_action, dtype=np.float32), device=device))
    a_norm = a_norm.reshape(1, 1, -1)  # [B=1, H=1, A]
    score = _flow_score_under(policy, obs, a_norm, score_monte_carlo_samples)
    return float(score.reshape(-1)[0])


@torch.no_grad()
def _chunk_score_under(
    policy: FlowMatchingActor,
    obs: Union[dict, torch.Tensor],
    env_chunk,
    score_monte_carlo_samples: int = 1,
) -> float:
    """Flow-matching score ``ell(a, s)`` for a full env-space action *chunk* under a FlowMatchingActor.

    Maps the env-space chunk ``[L, action_dim]`` into the policy's normalized [-1, 1] space and
    scores it as an in-distribution ``[1, horizon, action_dim]`` sequence (no per-action tiling).
    When the chunk length ``L`` differs from the scoring policy's horizon (e.g. the rollout and
    expert policies use different chunk sizes), the chunk is conformed to the policy horizon by
    truncation (``L`` too long) or last-step repeat-padding (``L`` too short). Returns the per-state
    score for the first env in the batch.
    """
    device = next(policy.parameters()).device
    chunk = torch.as_tensor(np.asarray(env_chunk, dtype=np.float32), device=device)
    if chunk.dim() == 1:
        chunk = chunk.unsqueeze(0)  # [A] -> [1, A]
    a_norm = policy.normalize_action(chunk)  # [L, A] in [-1, 1]

    horizon = int(policy.horizon)
    length = a_norm.shape[0]
    if length > horizon:
        a_norm = a_norm[:horizon]
    elif length < horizon:
        a_norm = torch.cat([a_norm, a_norm[-1:].expand(horizon - length, -1)], dim=0)

    a_norm = a_norm.reshape(1, horizon, -1)
    return float(_flow_score_under(policy, obs, a_norm, score_monte_carlo_samples).reshape(-1)[0])


def make_flow_mile_paired_criteria(
    score_monte_carlo_samples: int = 1,
    intervention_cost: float = 0.0,
    probit_scale: float = 1.0,
    stochastic: bool = True,
    threshold: float = 0.5,
    **_,
):
    """Sampling-free FlowMILE criterion that scores the proposed human vs robot action.

    Unlike :func:`make_flow_mile_intervention_criteria` (which Monte-Carlo marginalizes over action
    chunks sampled from BOTH policies via expensive Euler integration), this directly scores the two
    *already-proposed* env actions under the expert's velocity field:

        p = Phi( probit_scale * (ell_expert(a_human) - ell_expert(a_robot)) - intervention_cost )

    i.e. it intervenes when the robot's actual action fits the expert's velocity field worse than the
    human's own action would. This models a human with a **perfect model of the robot** — it judges
    the robot's specific action at this state rather than marginalizing over what the robot *might*
    do. It costs ~2 flow-matching-score evals per step (no ``sample_actions`` calls), so it is far
    faster than the marginal criterion and well suited to interactive simulated rollouts.

    ``score_monte_carlo_samples`` still controls the flow-matching (t, x0) draws used to estimate each
    ``ell(a, s)`` (set it to 1 for the cheapest, noisiest score). Both the expert and rollout policy
    must be FlowMatchingActors. Returns a function with the HITL criterion signature.

    When the rollout worker supplies the full predicted ``rollout_chunk`` / ``expert_chunk`` (env
    space, ``[L, action_dim]``), the in-distribution chunks are scored directly under the expert
    velocity field; otherwise it falls back to scoring the single proposed actions tiled across the
    horizon (exact only at ``horizon == 1``).
    """

    def criteria(obs, rollout_policy, expert_policy, rollout_action, expert_action,
                 rollout_chunk=None, expert_chunk=None):
        if rollout_chunk is not None and expert_chunk is not None:
            # Score the actual predicted chunks (in-distribution) under the expert's velocity field.
            s_human = _chunk_score_under(expert_policy, obs, expert_chunk, score_monte_carlo_samples)
            s_robot = _chunk_score_under(expert_policy, obs, rollout_chunk, score_monte_carlo_samples)
        else:
            # Fallback: score the single proposed actions (tiled across the horizon).
            s_human = _action_score_under(expert_policy, obs, expert_action, score_monte_carlo_samples)
            s_robot = _action_score_under(expert_policy, obs, rollout_action, score_monte_carlo_samples)
        arg = probit_scale * (s_human - s_robot) - intervention_cost
        p = float(normal_cdf(torch.tensor(arg, dtype=torch.float32)))
        intervene = bool(np.random.random() < p) if stochastic else bool(p > threshold)
        return intervene, (expert_action if intervene else rollout_action)

    return criteria


def make_flow_mile_window_criteria(
    window: int = 10,
    score_monte_carlo_samples: int = 1,
    intervention_cost: float = 0.0,
    probit_scale: float = 1.0,
    stochastic: bool = True,
    threshold: float = 0.5,
    **_,
):
    """Windowed FlowMILE criterion: an EMA over the per-step expert-vs-robot score gap.

    Mirrors :func:`...mile.modeling_mile.make_mile_window_criteria` with flow-matching scores. Per
    step ``g_t = ell_expert(a_expert_t) - ell_expert(a_robot_t) - c`` (>= 0 when the robot's
    *executed* action fits the expert's velocity field worse than the expert's own action). An EMA
    with decay ``alpha = 2/(window+1)`` smooths ``g_t`` so intervention reflects *sustained*
    divergence rather than a single-step blip; ``p = Phi(probit_scale * ema)``, then ``Bernoulli(p)``
    (stochastic) or ``p > threshold``. The single executed action is tiled across the expert's
    horizon for scoring.

    Stateful (EMA per episode); exposes ``.reset()`` (called by the rollout worker each episode).
    Much cheaper than the non-windowed criterion (no Euler-integration sampling — it scores the two
    already-proposed actions directly).
    """
    alpha = 2.0 / (float(max(1, window)) + 1.0)
    state = {"ema": None}

    def criteria(obs, rollout_policy, expert_policy, rollout_action, expert_action,
                 rollout_chunk=None, expert_chunk=None):
        s_expert = _action_score_under(expert_policy, obs, expert_action, score_monte_carlo_samples)
        s_robot = _action_score_under(expert_policy, obs, rollout_action, score_monte_carlo_samples)
        g = (s_expert - s_robot) - intervention_cost
        state["ema"] = g if state["ema"] is None else alpha * g + (1.0 - alpha) * state["ema"]
        p = float(normal_cdf(torch.tensor(probit_scale * state["ema"], dtype=torch.float32)))
        intervene = bool(np.random.random() < p) if stochastic else bool(p > threshold)
        return intervene, (expert_action if intervene else rollout_action)

    def reset():
        state["ema"] = None

    criteria.reset = reset
    return criteria
