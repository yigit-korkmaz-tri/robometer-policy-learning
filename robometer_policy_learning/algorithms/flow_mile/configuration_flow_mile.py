from dataclasses import dataclass
from typing import Optional, Tuple

from robometer_policy_learning.algorithms.configuration_algorithm import BaseAlgorithmConfig


@dataclass
class FlowMILEConfig(BaseAlgorithmConfig):
    """
    Configuration for the Flow MILE (FlowMILE) algorithm.

    FlowMILE is the flow-matching analogue of :class:`DiffusionMILEConfig`: it is MILE for a
    :class:`FlowMatchingActor`, using the conditional flow-matching loss as the log-probability
    proxy instead of the diffusion denoising loss. It consumes a pre-built ``FlowMatchingActor``
    (loaded from a Flow Matching checkpoint), so it does NOT carry the actor's network / flow
    hyperparameters — those live on the actor (e.g. ``sigma_min``). Only fields read by
    ``FlowMILE`` are defined here, and they mirror :class:`DiffusionMILEConfig` field-for-field.
    """

    # Runtime fields (inherited from BaseAlgorithmConfig: env, actor, critic, buffer, logger)

    # ----- Generic training parameters -----
    learning_starts: int = 0
    batch_size: int = 256
    num_updates_per_train_step: int = 1

    # ----- Optimizer -----
    actor_optimizer_lr: float = 1e-4
    actor_optimizer_eps: float = 1e-8
    actor_optimizer_weight_decay: float = 1e-6
    actor_optimizer_betas: Tuple[float, float] = (0.95, 0.999)
    clip_grad_norm: float = 1.0  # <= 0 disables gradient clipping

    # ----- Exponential moving average of weights (used for inference/eval) -----
    use_ema: bool = True
    ema_decay: float = 0.995

    # ----- Optional data-augmentation regularizers (parity with BC) -----
    obs_noise_std: float = 0.0
    action_noise_std: float = 0.0

    # ----- Diagnostics -----
    # If > 0, every N updates run the (expensive) Euler ODE sampler on the training batch and log
    # the resulting action MSE against the expert actions. 0 disables it.
    log_sample_metrics_every: int = 0
    # Score diagnostics (human / non-intervention / rollout score means) each cost extra flow-matching
    # forward passes, so they are computed only every N gradient steps rather than every step. <= 0
    # disables them entirely. The free per-class intervention-prob diagnostics are always logged.
    log_score_metrics_every: int = 25

    # Convex weight of the probit intervention (BCE) loss.
    lambda_intervention: float = 1.0
    # Probit threshold offset `c` (higher => the human is modelled as intervening less readily).
    intervention_cost: float = 0.0
    # Probit scale 'beta'
    probit_scale: float = 1.0
    # Weight applied to the expected rollout-policy score E_{a0~pi0} ell(a0,s) in the probit
    # difference (both the MILE marginal gap and the observed-action gap). 1.0 recovers the standard
    # MILE difference; larger values downweight the rollout baseline relative to the policy/human score.
    expected_rollout_score_weight: float = 1.0
    # Monte-Carlo samples K used to estimate the probit intervention probability.
    monte_carlo_samples: int = 50
    # Euler ODE steps for the Monte-Carlo action sampling (probit baseline / MILE marginal / anchor
    # chunks). None => use the actor's own num_inference_steps (as before). Set lower for cheaper MC
    # sampling; the deployment/eval sampler and the sample-MSE diagnostic keep the actor's full steps.
    mc_num_inference_steps: Optional[int] = None
    # Condition the intervention probability on the action for intervention steps.
    condition_intervention_on_action: bool = False
    # Condition the non-intervention baseline on the logged robot action: when True, the probit
    # baseline E_{a0~pi0} ell(a0,s) is replaced by ell(a_logged, s) on non-intervention (label-0)
    # transitions (the analogue of condition_intervention_on_action for the robot term).
    condition_nonintervention_on_robot: bool = False
    # Source of the action samples `a` in the non-intervention (label-0) marginal
    #     p(nu=1 | s, a_r) = E_a Phi(beta * (ell(a, s) - w * ell(a_r, s)) - c):
    #   "training" -> a ~ pi_theta, the policy being trained as the model of the human (MILE: the human's
    #                 own, unobserved preferred action);
    #   "rollout"  -> a ~ the stored collection-time pool at s, i.e. other actions the robot that
    #                 produced a_r could have taken. Pushing p -> 0 then reads "the human preferred the
    #                 accepted robot action over its sibling robot actions" (margin ~ c / beta), a
    #                 relative preference rather than BC. Label-1 rows are unchanged. Requires
    #                 condition_nonintervention_on_robot=True (else the gap compares rollout samples
    #                 with a rollout-sample baseline and is zero-mean whatever theta is) and
    #                 use_stored_rollout_samples=True (the samples must come from the policy that
    #                 produced a_r, which fresh rollout_policy samples are not across rounds).
    nonintervention_marginal: str = "training"
    # [nonintervention_marginal="rollout" only] true => stop-gradient through the sibling robot chunks'
    # scores ell(a_sib, s) in the label-0 marginal, so the preference "a_r over its siblings" can only be
    # satisfied by raising ell(a_r, s) (bounded: flow_loss_theta >= 0) and never by fitting the siblings
    # worse (unbounded). a_r and its siblings are i.i.d. draws of one policy, so without this the label-0
    # term can collapse the velocity field around the policy's own mode. Label-1 rows are unchanged
    # (their baseline keeps its gradient). The probit value itself is identical either way.
    detach_rollout_marginal: bool = False

    # ----- Flow-matching log-prob proxy (flow-matching loss) -----
    # Flow-matching samples (t, x0) used to estimate the per-sample score ell(a, s).
    # Higher => lower-variance score estimate at higher compute cost.
    score_monte_carlo_samples: int = 1
    # If True, use the reference-relative score ell_{theta,0} = loss_0 - loss_theta (online vs.
    # frozen rollout policy) instead of the plain score -loss_theta. Requires a rollout_policy.
    reference_relative_score: bool = True
    # [reference_relative_score only] true => the online and the frozen reference velocity fields are
    # scored on the SAME (t, x0) draws (common random numbers). ell = loss_0 - loss_theta is then a
    # paired difference: the (t, x0) noise that both losses share cancels instead of adding up, so the
    # per-sample score variance (which otherwise swamps the probit gap and pins Phi near 0.5) drops a lot.
    # The estimator stays unbiased; only its variance changes.
    shared_score_noise: bool = False

    # ----- Pre-intervention window (reaction-delay label noise) -----
    # Label-0 (accepted) rows within this many steps before the onset of a human takeover are dropped
    # from the intervention BCE (but still scored, for diagnostics). The human was already reacting to
    # those steps, so "accepted" is a noisy label exactly where the probit would flag the action as risky
    # and the label-0 BCE would reinforce it hardest (SIRIUS gives them weight 0 for the same reason).
    # The flag is written to each transition's info by the HITL loop (scripts/train_hitl.py).
    # 0 disables it.
    pre_intervention_window: int = 0

    # ----- Collection-time (offline) rollout samples for the probit baseline -----
    # When True, the rollout-policy samples used for the probit baseline E_{a0~pi0} ell(a0,s) are NOT
    # drawn fresh from the current frozen rollout policy every step. Instead a pool of action chunks
    # is precomputed once per transition, at the time that transition is collected (see
    # FlowMILE.precompute_rollout_samples, called from the HITL loop right after set_rollout_policy),
    # stored on the transition's info dict, and randomly subsampled each step. In the iterative HITL
    # setting this pins each state's negative samples to the policy that actually collected it: a
    # round-1 intervention state keeps round-1 rollout samples even when trained in round 3, instead
    # of being compared against a round-3 policy already trained (rounds 1-2) to imitate its recorded
    # human correction (which would collapse the MILE gap). Only the online buffer is precomputed;
    # transitions without a stored pool (e.g. offline anchor demos) fall back to fresh current-policy
    # samples for that row. Off => original behaviour (always sample fresh from the rollout policy).
    use_stored_rollout_samples: bool = False
    # Number of rollout-action chunks stored per transition (the pool N). Each training step randomly
    # draws monte_carlo_samples of them per state, so N should be >= monte_carlo_samples to restore
    # per-step baseline randomness. Memory cost is ~ N * horizon * action_dim floats per transition.
    stored_rollout_pool_size: int = 50
    # Requires use_stored_rollout_samples=True. When True, the frozen ``rollout_policy`` is the INITIAL
    # (pretrained) policy pi_0 for the whole HITL run instead of a per-round snapshot. The stored pools
    # still come from each round's actual collection policy (the HITL loop passes it to
    # precompute_rollout_samples explicitly), so the probit baseline stays tied to the policy the human
    # reacted to. What changes is every OTHER use of rollout_policy: the reference in
    # reference_relative_score, the anchor-loss target, and the fresh-sample fallback for rows without
    # a pool (e.g. offline_mode='self' anchors, which pi_0 collected). Without stored pools the probit
    # baseline itself would come from pi_0 for data collected by later policies, hence the requirement.
    fixed_initial_rollout_policy: bool = False

    # ----- Anchor regularizer (fine-tuning stability) -----
    # Coefficient for matching the online velocity field to the frozen rollout velocity field on
    # actions sampled from the rollout policy. 0 disables the anchor loss.
    anchor_loss_weight: float = 0.0
    # Rollout-policy action samples used to estimate the anchor loss; must be >= 1.
    anchor_monte_carlo_samples: int = 1

    # ----- Proximal score regularizer (score-magnitude stability) -----
    # Coefficient for the symmetric softplus proximal penalty
    # L_prox = mean 0.5 * [softplus(r) + softplus(-r)] applied to the online actor's score r of the
    # rollout-policy samples (the probit baseline term). It keeps that score near 0, penalizing the
    # tendency to satisfy the MILE gap by driving the rollout score strongly negative rather than by
    # raising the human-correction score. 0 disables it. Uses the same score definition as the probit
    # (reference-relative when reference_relative_score=True).
    proximal_loss_weight: float = 0.0

    # ----- Running-stats normalization of the marginal score gap (ell_theta - E[ell_rollout]) -----
    # When True, the per-state score gap fed to the probit is standardized by an EMA of its running
    # mean/variance BEFORE applying probit_scale / intervention_cost. This decouples those two
    # hyperparameters from the (arbitrary, drifting) absolute scale of the flow-matching score, so
    # the CDF argument stays near unit scale and probit_scale~1 / intervention_cost~0 are sensible
    # starting points.
    normalize_score_gaps: bool = False
    # EMA decay for the running score-gap mean/variance (closer to 1 => slower, smoother tracking).
    score_gap_ema_decay: float = 0.99
    # Numerical floor added to the running variance before taking the square root.
    score_gap_norm_eps: float = 1e-6
    # Lower bound on the normalization std (guards against div-by-tiny when gaps are near-constant).
    score_gap_std_min: float = 0.1
    # Clip the standardized gap to +/- this value (<= 0 disables clipping); keeps the CDF arg bounded.
    score_gap_clip: float = 5.0

    @property
    def algorithm_class(self):
        from robometer_policy_learning.algorithms.flow_mile import FlowMILE

        return FlowMILE
