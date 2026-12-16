#!/usr/bin/env python3
"""Collect human-in-the-loop rollouts and save them as a robomimic-style HDF5 dataset.

Starting from a pretrained policy (the data-collection / rollout policy), this runs HITL rollouts
exactly like ``scripts/train_hitl.py`` collection phase — keyboard/SpaceMouse teleop, or a simulated
human (frozen expert + intervention criterion) — and writes the collected trajectories to an HDF5
file in the layout consumed by :class:`H5ReplayBuffer`:

    /data.attrs["env_args"]            (copied from the source dataset, so the env can be rebuilt)
    /data/demo_{i}/actions             [N, action_dim]   env-space actions actually executed
    /data/demo_{i}/rewards             [N]
    /data/demo_{i}/dones               [N]               1 at the episode's terminal/truncated step
    /data/demo_{i}/intervention        [N]               per-step HITL label (0=policy, 1=human)
    /data/demo_{i}/obs/{key}           [N, ...]           RAW observations (lowdim un-normalized)

Notes on conventions (to stay compatible with H5ReplayBuffer):
  * Observations are stored RAW: the collection worker z-scores low-dim obs for the policy's act(),
    so we un-normalize them back with the same stats before writing. Downstream you can therefore
    load with ``normalize_lowdim_obs=True`` (recomputes stats from the data) just like any dataset.
  * Actions are stored in ENV space; H5ReplayBuffer maps them to [-1, 1] at sample time via
    ``min_action`` / ``max_action`` (also written under ``/meta`` here for convenience).
  * The per-step ``intervention`` dataset preserves the HITL label that MILE / DiffusionMILE need.
    The stock H5ReplayBuffer only supports a single ``default_intervention_label`` and IGNORES this
    per-demo dataset; a small loader extension (added when wiring train_hitl_offline.py) is required
    to surface it as ``info['intervention']``.

``load_dir`` points at a *pretraining run output directory* (same as train_hitl.py): env / training /
model / policy are read from ``load_dir/.hydra/config.yaml`` and the actor from
``load_dir/checkpoints/<step>/actor.pt``.

Usage:
    uv run python scripts/collect_hitl_rollout.py --config-name robomimic_collect_hitl \
        load_dir=/path/to/dp_run hitl.human_mode=simulated \
        hitl.expert_load_dir=/path/to/expert_run \
        hitl.collect_num_rollouts=50 hitl.collect_output_path=/path/to/hitl_rollouts.hdf5

    # toggle: you decide WHEN to take over, a frozen expert supplies the corrections
    uv run python scripts/collect_hitl_rollout.py --config-name robomimic_collect_hitl \
        load_dir=/path/to/policy_run hitl.human_mode=toggle \
        hitl.expert_load_dir=/path/to/expert_run hitl.expert_checkpoint=<step> \
        teleop.step_fps=20 teleop.expert_step_fps=5 hitl.num_videos=3

``hitl.human_mode``: "real" (teleop), "simulated" (expert + criterion, headless) or "toggle" (the
human presses the takeover key to decide WHEN to intervene; the frozen ``hitl.expert_load_dir``
policy supplies the actions while in control).

Controls (hitl.human_mode=real / toggle):
  * Keyboard:   Tab = take/release control, wasd/rf + zx/tg/cv to move, space = gripper,
                n = skip episode (discard), ESC = finish collection early (save & exit).
  * SpaceMouse: Tab = take/release control, move/twist the puck to move,
                left button = toggle gripper, n = skip episode (discard),
                ESC = finish collection early (save & exit).
  * Toggle:     Tab = take/release control (expert drives while taken over), n = skip episode,
                ESC = finish collection early (save & exit).
  'n' works in every mode, including while the policy is still driving. Taking over keeps a
  closed gripper closed. Motion scale: ``teleop.pos_sensitivity`` / ``teleop.rot_sensitivity``
  (default 1.0). ``teleop.step_fps=<N>`` slows every step (policy and human) to ~N steps/s on screen
  so the human has time to take over and steer (null = full speed; only wall-clock pacing changes,
  not the sim). In toggle mode ``teleop.expert_step_fps=<M>`` paces the expert-driven steps separately
  (null = use step_fps). ``teleop.cmd_deadzone`` ignores teleop commands smaller than it (sensor drift).
  In toggle mode ``hitl.expert_pos_scale`` / ``hitl.expert_rot_scale`` multiply the expert's delta
  translation / rotation (gripper untouched), e.g. to match the policy's action magnitude. Unlike the
  fps caps this changes the executed AND stored actions.

Videos: ``hitl.num_videos=<K>`` saves mp4s of the first K KEPT rollouts (-1 = all) under
``<hydra_output_dir>/videos``. Frames are recorded once per env step and played back at the env's
control frequency, so the videos are real-time regardless of ``teleop.step_fps``. ``debug=true``
records every kept rollout too.
"""

import os

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import cv2  # noqa: F401  (import order matters; keep above torch)

import json
from collections import OrderedDict
from datetime import datetime
from typing import Optional

import h5py
import numpy as np
import torch
from hydra import main as hydra_main
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from robometer_policy_learning.utils.logging_compat import get_logger, setup_loguru_logging
from robometer_policy_learning.algorithms.dp.modeling_dp import DiffusionActor
from robometer_policy_learning.algorithms.flow_matching.modeling_flow import FlowMatchingActor
from robometer_policy_learning.buffers.h5_replay_buffer import H5ReplayBuffer
from robometer_policy_learning.buffers.replay_buffer import ReplayBuffer
from robometer_policy_learning.buffers.samplers import RandomSampler
from robometer_policy_learning.envs.robosuite_wrappers import setup_robomimic_env
from robometer_policy_learning.rollouts.evaluation_worker import EvaluationWorker
from robometer_policy_learning.utils.hitl_utils import (
    HitlRolloutWorker,
    _find_robosuite_env,
    analyze_intervention_segments,
    describe_control_mode,
    get_intervention_criteria,
    scale_expert,
)
from robometer_policy_learning.utils.numpy_compat import allow_numpy2_rng_pickles

logger = get_logger()
# Actors trained in the robometer (numpy 2) env pickle an RNG that numpy 1.26 can't rebuild.
allow_numpy2_rng_pickles()

LABEL_OFFLINE = 2


def _load_pretrain_cfg(load_dir: str) -> DictConfig:
    """Load the Hydra config saved by the pretraining run at ``load_dir/.hydra/config.yaml``."""
    cfg_path = os.path.join(load_dir, ".hydra", "config.yaml")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(
            f"Pretraining config not found at {cfg_path}. load_dir must be a pretraining run output "
            "directory (it should contain .hydra/config.yaml and checkpoints/<step>/actor.pt)."
        )
    return OmegaConf.load(cfg_path)


def _resolve_checkpoint_dir(load_dir: str, checkpoint=None) -> str:
    """Resolve the checkpoint directory (containing ``actor.pt``) inside a pretraining run dir."""
    if os.path.exists(os.path.join(load_dir, "actor.pt")):
        return load_dir
    ckpt_root = os.path.join(load_dir, "checkpoints")
    if not os.path.isdir(ckpt_root):
        raise FileNotFoundError(f"No 'checkpoints/' directory under {load_dir} (and no actor.pt directly in it).")
    if checkpoint is not None:
        cand = os.path.join(ckpt_root, str(checkpoint))
        if not os.path.exists(os.path.join(cand, "actor.pt")):
            raise FileNotFoundError(f"actor.pt not found in {cand} (checkpoint={checkpoint!r}).")
        return cand
    steps = [d for d in os.listdir(ckpt_root) if os.path.exists(os.path.join(ckpt_root, d, "actor.pt"))]
    if not steps:
        raise FileNotFoundError(f"No '<step>/actor.pt' checkpoints found under {ckpt_root}.")
    if "latest" in steps:
        chosen = "latest"
    else:
        numeric = [d for d in steps if d.isdigit()]
        chosen = max(numeric, key=int) if numeric else sorted(steps)[-1]
    return os.path.join(ckpt_root, chosen)


# Env obs key carrying the toggle-mode expert's own raw state when its low-dim obs differ from the policy's.
EXPERT_STATE_KEY = "expert_state"


def _toggle_expert_obs(cfg: DictConfig) -> Optional[dict]:
    """Decide how a toggle-mode expert must be fed, from its pretraining config.

    Returns None when the expert sees the same obs as the policy (same ``use_full_state`` and
    low-dim normalization), else ``{"full_state": bool}``: the HITL env then also emits the
    expert's RAW state under ``EXPERT_STATE_KEY`` and the expert reads that instead of the
    policy's (possibly z-scored, possibly proprio-only) ``state``. E.g. an image Can policy
    (use_full_state=false, normalize_lowdim_obs=true) with a full-state RL expert.
    """
    expert_dir = OmegaConf.select(cfg, "hitl.expert_load_dir", default=None)
    if not expert_dir:
        return None
    # expert_load_dir is a run dir, or (backward compat) a checkpoint dir <run>/checkpoints/<step>.
    candidates = [expert_dir, os.path.join(expert_dir, os.pardir, os.pardir)]
    cfg_paths = [os.path.join(d, ".hydra", "config.yaml") for d in candidates]
    cfg_path = next((c for c in cfg_paths if os.path.exists(c)), None)
    if cfg_path is None:
        logger.warning(
            f"No .hydra/config.yaml for the expert under {expert_dir}: cannot check its obs, assuming they "
            "match the policy's (copy the expert run's .hydra/ alongside its checkpoint to enable the check)."
        )
        return None
    ecfg = OmegaConf.load(cfg_path)
    policy_full = bool(OmegaConf.select(cfg, "env.use_full_state", default=False))
    policy_norm = bool(OmegaConf.select(cfg, "training.normalize_lowdim_obs", default=False) or False)
    expert_full = bool(OmegaConf.select(ecfg, "env.use_full_state", default=False))
    expert_norm = bool(OmegaConf.select(ecfg, "training.normalize_lowdim_obs", default=False) or False)
    if expert_full == policy_full and expert_norm == policy_norm:
        return None
    if expert_norm:
        raise NotImplementedError(
            f"Toggle expert ({cfg_path}) normalizes its low-dim obs but the policy's obs differ from it; "
            "feeding it would need the expert's dataset stats. Use an expert trained on raw state."
        )
    expert_drop = set(OmegaConf.select(ecfg, "env.extra_keys_to_drop", default=[]) or [])
    if not {"agentview_image", "robot0_eye_in_hand_image"} <= expert_drop:
        raise NotImplementedError(
            f"Toggle expert ({cfg_path}) uses image obs and its low-dim obs differ from the policy's; only "
            "low-dim experts can be fed a separate state."
        )
    logger.info(
        f"Toggle expert obs differ from the policy's (expert: use_full_state={expert_full}, normalized={expert_norm}; "
        f"policy: use_full_state={policy_full}, normalized={policy_norm}). The HITL env also emits the expert's raw "
        f"state as '{EXPERT_STATE_KEY}' (hidden from the policy and the buffers); the expert reads it as 'state'."
    )
    return {"full_state": expert_full}


def _to_np(x):
    """Convert a stored obs/action value (numpy or cpu torch tensor) to a numpy array."""
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _read_source_env_args(dataset_path: str):
    """Return the ``data.attrs['env_args']`` JSON string from the source dataset (or None)."""
    try:
        with h5py.File(dataset_path, "r") as f:
            if "data" in f and "env_args" in f["data"].attrs:
                return f["data"].attrs["env_args"]
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Could not read env_args from {dataset_path}: {e}")
    return None


def _write_h5(
    online_buffer,
    output_path,
    *,
    lowdim_stats,
    action_min,
    action_max,
    env_args,
    meta_extra,
):
    """Write the collected online buffer to a robomimic-style HDF5 file.

    Transitions are grouped into demos by ``episode_id`` (in first-seen order), sorted by
    ``step_in_episode``. Low-dim obs are un-normalized back to raw using ``lowdim_stats`` (the
    inverse of the collection worker's z-scoring) so the file follows the raw-obs convention.
    """
    transitions = [t for t in online_buffer.get_all_transitions() if t is not None]
    if not transitions:
        raise RuntimeError("Online buffer is empty; nothing to write.")

    episodes = OrderedDict()
    for t in transitions:
        episodes.setdefault(t.episode_id, []).append(t)
    for eid in episodes:
        episodes[eid].sort(key=lambda x: int(x.step_in_episode))

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    total = 0
    intervention_total = 0
    with h5py.File(output_path, "w") as f:
        data_grp = f.create_group("data")
        for i, (eid, trs) in enumerate(episodes.items()):
            n = len(trs)
            g = data_grp.create_group(f"demo_{i}")

            actions = np.stack([_to_np(t.action).astype(np.float32).reshape(-1) for t in trs], axis=0)
            rewards = np.asarray([float(t.reward) for t in trs], dtype=np.float32)
            dones = np.asarray([float(bool(t.done) or bool(t.truncated)) for t in trs], dtype=np.float32)
            interv = np.asarray(
                [int(round(float((t.info or {}).get("intervention", 0)))) for t in trs], dtype=np.int64
            )

            g.create_dataset("actions", data=actions)
            g.create_dataset("rewards", data=rewards)
            g.create_dataset("dones", data=dones)
            g.create_dataset("intervention", data=interv)

            obs_grp = g.create_group("obs")
            for key in trs[0].obs.keys():
                seq = np.stack([_to_np(t.obs[key]) for t in trs], axis=0)
                if key in lowdim_stats:  # invert the worker's z-score -> raw
                    st = lowdim_stats[key]
                    seq = (seq.astype(np.float32) * st["std"] + st["mean"]).astype(np.float32)
                # gzip-compress image-like obs (per-step ndim >= 2) to keep files reasonable.
                kwargs = {"compression": "gzip"} if seq.ndim >= 3 else {}
                obs_grp.create_dataset(key, data=seq, **kwargs)

            g.attrs["num_samples"] = n
            total += n
            intervention_total += int((interv == 1).sum())

        data_grp.attrs["total"] = total
        if env_args is not None:
            data_grp.attrs["env_args"] = env_args  # robomimic env-rebuild metadata

        # ---- /meta: action bounds, source low-dim stats, and collection provenance ----
        meta_grp = f.create_group("meta")
        if action_min is not None and action_max is not None:
            meta_grp.create_dataset("min_action", data=np.asarray(action_min, dtype=np.float32))
            meta_grp.create_dataset("max_action", data=np.asarray(action_max, dtype=np.float32))
        if lowdim_stats:
            ls = meta_grp.create_group("lowdim_stats")
            for key, st in lowdim_stats.items():
                kg = ls.create_group(key)
                kg.create_dataset("mean", data=np.asarray(st["mean"], dtype=np.float32))
                kg.create_dataset("std", data=np.asarray(st["std"], dtype=np.float32))
        meta_grp.attrs["info"] = json.dumps(meta_extra)

    return {
        "num_demos": len(episodes),
        "total_transitions": total,
        "intervention_transitions": intervention_total,
        "intervention_fraction": (intervention_total / total) if total else 0.0,
    }


@hydra_main(version_base=None, config_path="../robometer_policy_learning/configs", config_name="config")
def main(cfg: DictConfig):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = HydraConfig.get().runtime.output_dir
    log_level = OmegaConf.select(cfg, "logging.log_level", default="INFO")
    setup_loguru_logging(log_level=log_level, output_dir=output_dir)

    # ---- Adopt env / training / model / policy from the pretraining run's saved Hydra config. ----
    load_dir = OmegaConf.select(cfg, "load_dir", default=None)
    if not load_dir:
        raise ValueError("Set load_dir=<pretraining run dir> (contains .hydra/config.yaml and checkpoints/<step>/actor.pt).")
    pre_cfg = _load_pretrain_cfg(load_dir)
    OmegaConf.set_struct(cfg, False)
    for key in ("env", "training", "model", "policy"):
        if key in pre_cfg:
            cfg[key] = pre_cfg[key]
    OmegaConf.set_struct(cfg, True)
    OmegaConf.resolve(cfg)
    logger.info(f"Adopted env/training/model/policy from {os.path.join(load_dir, '.hydra', 'config.yaml')}")

    # ---- Data-collection (rollout) policy ----
    ckpt_dir = _resolve_checkpoint_dir(load_dir, OmegaConf.select(cfg, "checkpoint", default=None))
    actor_path = os.path.join(ckpt_dir, "actor.pt")
    if not os.path.exists(actor_path):
        raise FileNotFoundError(f"actor.pt not found in {actor_path}.")
    actor = torch.load(actor_path, map_location=device, weights_only=False).to(device)
    actor.eval()
    logger.info(f"Loaded rollout actor {type(actor).__name__} from {actor_path}")
    if OmegaConf.select(cfg, "env.dino_image_keys", default=None):
        raise NotImplementedError("DINO-embedding (Mode A) policies are not supported by the HITL collector yet.")

    remove_obs_keys = list(getattr(actor, "remove_obs_keys", None) or OmegaConf.select(cfg, "env.extra_keys_to_drop", default=[]) or [])

    # Toggle-mode expert whose low-dim obs differ from the policy's: the env also emits its raw state.
    human_mode = str(OmegaConf.select(cfg, "hitl.human_mode", default="real")).lower()
    expert_obs = _toggle_expert_obs(cfg) if human_mode == "toggle" else None
    if expert_obs is not None:
        remove_obs_keys.append(EXPERT_STATE_KEY)  # never shown to the policy or stored

    # ---- Single, non-chunked teleop/collection env (worker manages chunking manually). ----
    dataset_path = cfg.env.h5_dataset_path
    env, _ = setup_robomimic_env(
        dataset_path=dataset_path,
        n_envs=1,
        device=device,
        seed=OmegaConf.select(cfg, "hitl.seed", default=0),
        max_episode_steps=cfg.env.max_episode_steps,
        use_full_state=cfg.env.use_full_state,
        terminate_on_success=True,
        chunk_size=None,
        n_action_steps=1,
        expert_state_key=EXPERT_STATE_KEY if expert_obs is not None else None,
        expert_full_state=bool(expert_obs and expert_obs["full_state"]),
    )
    action_dim = int(env.single_action_space.shape[0])
    logger.info(f"Control mode: {describe_control_mode(env)}")
    asp = env.single_action_space
    if asp is not None and np.all(np.isfinite(asp.low)) and np.all(np.isfinite(asp.high)):
        action_min = np.asarray(asp.low, dtype=np.float32)
        action_max = np.asarray(asp.high, dtype=np.float32)
    else:
        action_min = action_max = None

    n_exec = int(OmegaConf.select(cfg, "training.n_action_steps", default=1) or 1)
    normalize_lowdim = bool(OmegaConf.select(cfg, "training.normalize_lowdim_obs", default=False))
    store_only_human = bool(OmegaConf.select(cfg, "hitl.store_only_human", default=False))

    # ---- Intervention source: keyboard/spacemouse teleop, a simulated human, or expert-toggle. ----
    expert_policy, intervention_criteria = None, None
    if human_mode == "simulated":
        expert_dir = OmegaConf.select(cfg, "hitl.expert_load_dir", default=None)
        if not expert_dir:
            raise ValueError("hitl.human_mode=simulated requires hitl.expert_load_dir.")
        expert_ckpt_dir = _resolve_checkpoint_dir(expert_dir, OmegaConf.select(cfg, "hitl.expert_checkpoint", default=None))
        expert_path = os.path.join(expert_ckpt_dir, "actor.pt")
        if not os.path.exists(expert_path):
            raise FileNotFoundError(f"actor.pt not found in {expert_path} (simulated-human expert).")
        expert_policy = torch.load(expert_path, map_location=device, weights_only=False).to(device)
        criteria_name = str(OmegaConf.select(cfg, "hitl.intervention_criteria", default="never"))
        if criteria_name.startswith("diffusion_mile"):
            for role, pol in (("expert", expert_policy), ("rollout/actor", actor)):
                if not isinstance(pol, DiffusionActor):
                    raise TypeError(
                        f"hitl.intervention_criteria='{criteria_name}' requires a DiffusionActor {role}, "
                        f"got {type(pol).__name__}."
                    )
        elif criteria_name.startswith("flow_mile"):
            for role, pol in (("expert", expert_policy), ("rollout/actor", actor)):
                if not isinstance(pol, FlowMatchingActor):
                    raise TypeError(
                        f"hitl.intervention_criteria='{criteria_name}' requires a FlowMatchingActor {role}, "
                        f"got {type(pol).__name__}."
                    )
        elif criteria_name.startswith("mile"):
            for role, pol in (("expert", expert_policy), ("rollout/actor", actor)):
                if isinstance(pol, (DiffusionActor, FlowMatchingActor)):
                    raise TypeError(
                        f"hitl.intervention_criteria='{criteria_name}' requires a Gaussian Actor {role}, "
                        f"got {type(pol).__name__}."
                    )
        criteria_kwargs = dict(
            window=int(OmegaConf.select(cfg, "hitl.criteria_window", default=10)),
            intervention_cost=float(OmegaConf.select(cfg, "hitl.criteria_intervention_cost", default=0.0)),
        )
        for cfg_key, kw, cast in (
            ("hitl.criteria_num_samples", "num_samples", int),
            ("hitl.criteria_score_mc_samples", "score_monte_carlo_samples", int),
            ("hitl.criteria_probit_scale", "probit_scale", float),
            ("hitl.criteria_stochastic", "stochastic", bool),
            ("hitl.criteria_threshold", "threshold", float),
        ):
            val = OmegaConf.select(cfg, cfg_key, default=None)
            if val is not None:
                criteria_kwargs[kw] = cast(val)
        intervention_criteria = get_intervention_criteria(criteria_name, **criteria_kwargs)
        logger.info(f"Simulated human: expert={type(expert_policy).__name__} from {expert_path}, criteria='{criteria_name}'")
    elif human_mode == "toggle":
        # The human decides WHEN to take over (takeover key); the frozen expert, not a teleop device,
        # supplies the actions while in control. No criterion is used.
        expert_dir = OmegaConf.select(cfg, "hitl.expert_load_dir", default=None)
        if not expert_dir:
            raise ValueError("hitl.human_mode=toggle requires hitl.expert_load_dir.")
        expert_ckpt_dir = _resolve_checkpoint_dir(expert_dir, OmegaConf.select(cfg, "hitl.expert_checkpoint", default=None))
        expert_path = os.path.join(expert_ckpt_dir, "actor.pt")
        if not os.path.exists(expert_path):
            raise FileNotFoundError(f"actor.pt not found in {expert_path} (toggle-mode expert).")
        expert_policy = torch.load(expert_path, map_location=device, weights_only=False).to(device)
        logger.info(
            f"Toggle mode: human controls takeover timing; expert {type(expert_policy).__name__} "
            f"from {expert_path} supplies actions while in control."
        )
        expert_policy = scale_expert(
            expert_policy,
            env,
            pos_scale=OmegaConf.select(cfg, "hitl.expert_pos_scale", default=None),
            rot_scale=OmegaConf.select(cfg, "hitl.expert_rot_scale", default=None),
        )
    elif human_mode != "real":
        raise ValueError(f"hitl.human_mode must be 'real', 'simulated' or 'toggle', got {human_mode!r}.")

    # ---- Low-dim obs normalization stats (built from the source dataset, matching the policy). The
    # worker z-scores obs for act(); we invert this when writing raw obs to the H5. ----
    lowdim_stats = {}
    if normalize_lowdim:
        logger.info("Building offline H5 buffer to recover low-dim obs normalization stats...")
        offline_buffer = H5ReplayBuffer(
            h5_paths=[dataset_path],
            sampler=RandomSampler(),
            remove_obs_keys=list(remove_obs_keys),
            min_action=action_min,
            max_action=action_max,
            normalize_lowdim_obs=True,
        )
        lowdim_stats = offline_buffer.lowdim_obs_stats
        logger.info(f"Low-dim obs normalization keys: {list(lowdim_stats.keys())}")

    debug = bool(OmegaConf.select(cfg, "debug", default=False))
    # ---- Pre-collection sanity eval (simulated human only): evaluate the rollout (initial) policy
    # and the simulated expert over `pre_collection_eval_episodes` episodes BEFORE collecting, so we
    # can confirm the expert is meaningfully better than the rollout policy. If they perform
    # similarly, the simulated corrections are near-in-distribution and give little/no HITL training
    # signal -- regenerate with a stronger expert or a weaker rollout policy. Uses a separate chunked
    # eval env (like train_hitl.py) so chunked actors execute open-loop. ----
    if human_mode == "simulated" and not debug:
        eval_env, _ = setup_robomimic_env(
            dataset_path=dataset_path,
            n_envs=1,
            device=device,
            seed=OmegaConf.select(cfg, "hitl.seed", default=0) + 14,
            max_episode_steps=cfg.env.max_episode_steps,
            use_full_state=cfg.env.use_full_state,
            terminate_on_success=True,
            chunk_size=OmegaConf.select(cfg, "training.chunk_size", default=None),
            n_action_steps=n_exec,
        )
        eval_worker = EvaluationWorker(
            eval_env=eval_env,
            device=device,
            num_episodes=100,
            record_video=False,
            logger=None,
            lowdim_obs_stats=lowdim_stats,
        )
        logger.info(f"Pre-collection eval (100 eps): rollout (initial) policy...")
        rollout_metrics = eval_worker.run(actor)
        logger.info(f"Pre-collection eval (100 eps): simulated expert...")
        expert_metrics = eval_worker.run(expert_policy)
        r_sr = float(rollout_metrics.get("success_rate", float("nan")))
        e_sr = float(expert_metrics.get("success_rate", float("nan")))
        logger.info(
            f"Pre-collection eval: rollout success_rate={r_sr:.3f}, expert success_rate={e_sr:.3f}, "
            f"gap={e_sr - r_sr:+.3f}"
        )
        if e_sr - r_sr < 0.1:
            logger.warning(
                "Simulated expert is NOT meaningfully better than the rollout policy (gap < 0.10). "
                "Its corrections will be near-in-distribution, giving little/no HITL training signal "
                "(flat MILE losses, non-discriminating probit). Use a stronger expert or a weaker "
                "rollout policy before collecting."
            )

    # ---- Online buffer accumulating the collected rollouts (sampler unused during collection). ----
    online_buffer = ReplayBuffer(
        capacity=int(OmegaConf.select(cfg, "hitl.online_buffer_capacity", default=200000)),
        remove_obs_keys=list(remove_obs_keys),
        sampler=RandomSampler(),
        min_action=action_min,
        max_action=action_max,
    )

    if human_mode == "simulated":
        enable_render = False
    else:
        enable_render = bool(OmegaConf.select(cfg, "teleop.enable_render", default=True))
    # Example videos of kept rollouts: num_videos=K records the first K (-1 = all); debug records all.
    num_videos = int(OmegaConf.select(cfg, "hitl.num_videos", default=0) or 0)
    if debug:
        num_videos = -1
    record_video = num_videos != 0
    video_dir = os.path.join(output_dir, "debug_videos" if debug else "videos") if record_video else None
    worker = HitlRolloutWorker(
        env=env,
        actor=actor,
        online_buffer=online_buffer,
        device=device,
        action_dim=action_dim,
        lowdim_stats=lowdim_stats,
        remove_obs_keys=remove_obs_keys,
        n_action_steps=n_exec,
        store_only_human=store_only_human,
        expert_policy=expert_policy,
        intervention_criteria=intervention_criteria,
        expert_teleop=(human_mode == "toggle"),
        expert_obs_map={"state": EXPERT_STATE_KEY} if expert_obs is not None else None,
        intervention_hold=int(OmegaConf.select(cfg, "hitl.criteria_intervention_hold", default=1)),
        sim_execution_horizon=OmegaConf.select(cfg, "hitl.sim_execution_horizon", default=None),
        enable_render=enable_render,
        teleop_device=str(OmegaConf.select(cfg, "teleop.device", default="keyboard")),
        takeover_key=str(OmegaConf.select(cfg, "teleop.takeover_key", default="tab")),
        pos_sensitivity=float(OmegaConf.select(cfg, "teleop.pos_sensitivity", default=1.0)),
        rot_sensitivity=float(OmegaConf.select(cfg, "teleop.rot_sensitivity", default=1.0)),
        step_fps=OmegaConf.select(cfg, "teleop.step_fps", default=None),
        expert_step_fps=OmegaConf.select(cfg, "teleop.expert_step_fps", default=None),
        cmd_eps=float(OmegaConf.select(cfg, "teleop.cmd_deadzone", default=1e-6)),
        camera=OmegaConf.select(cfg, "teleop.camera", default="agentview"),
        wrist_camera=OmegaConf.select(cfg, "teleop.wrist_camera", default="robot0_eye_in_hand"),
        show_wrist=bool(OmegaConf.select(cfg, "teleop.show_wrist", default=True)),
        record_video=record_video,
        video_dir=video_dir,
        # One frame per env step played at the control rate => real-time video, independent of step_fps.
        video_fps=int(getattr(_find_robosuite_env(env), "control_freq", 20) or 20),
        # Simulated collection is autonomous: don't grab the teleop device (e.g. the single SpaceMouse).
        human_teleop=human_mode in ("real", "toggle"),
    )
    if human_mode == "toggle":
        worker.check_expert_inputs()  # fail now, not at the human's first takeover

    # =====================================================================================
    # Collection loop
    # =====================================================================================
    num_target = int(OmegaConf.select(cfg, "hitl.collect_num_rollouts", default=OmegaConf.select(cfg, "hitl.rollouts_per_iter", default=10)))
    keep_only_hitl = bool(OmegaConf.select(cfg, "hitl.keep_only_hitl_rollouts", default=False))
    output_path = OmegaConf.select(cfg, "hitl.collect_output_path", default=None) or os.path.join(output_dir, "hitl_rollouts.hdf5")

    logger.info(
        f"Collecting {num_target} successful rollouts "
        f"(human_mode={human_mode}, store_only_human={store_only_human}, "
        f"keep_only_hitl_rollouts={keep_only_hitl}) -> {output_path}"
    )

    # Count KEPT rollouts (stored>0) toward the target: an episode is kept only if it passes the
    # require_success / keep_only_hitl_rollouts (>=1 intervention) filters in rollout_episode.
    collected, attempt, num_success = 0, 0, 0
    try:
        while collected < num_target:
            steps, human_steps, stored, success = worker.rollout_episode(
                f"ep{attempt}", phase="COLLECT", allow_human=True, store=True,
                require_success=True, require_intervention=keep_only_hitl,
            )
            attempt += 1
            num_success += int(bool(success))
            collected += int(stored > 0)
            if num_videos > 0 and collected >= num_videos:
                worker.record_video = False  # first K kept rollouts recorded; the rest are not
            logger.info(
                f"  rollout {attempt}: success={bool(success)} steps={steps} human_steps={human_steps} "
                f"stored={stored} | kept {collected}/{num_target}"
            )
    except KeyboardInterrupt:
        logger.info("Interrupted; writing what has been collected so far.")
    finally:
        worker.close()
        if human_mode == "simulated" and not debug:
            eval_env.close()
        env.close()

    # =====================================================================================
    # Write the dataset
    # =====================================================================================
    if online_buffer.is_empty():
        logger.warning("Online buffer is empty; nothing written.")
        return

    # ---- Segment analysis of the collected data: intervention rate + human-segment length
    # distribution vs chunk_size (short segments => diluted/dropped label-1 chunks => weak signal). ----
    analyze_intervention_segments(
        online_buffer,
        chunk_size=OmegaConf.select(cfg, "training.chunk_size", default=None),
        context="collected",
    )

    env_args = _read_source_env_args(dataset_path)
    meta_extra = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "load_dir": load_dir,
        "checkpoint": OmegaConf.select(cfg, "checkpoint", default=None),
        "source_dataset": dataset_path,
        "human_mode": human_mode,
        "expert_load_dir": OmegaConf.select(cfg, "hitl.expert_load_dir", default=None)
        if human_mode in ("simulated", "toggle") else None,
        "expert_pos_scale": OmegaConf.select(cfg, "hitl.expert_pos_scale", default=None)
        if human_mode == "toggle" else None,
        "expert_rot_scale": OmegaConf.select(cfg, "hitl.expert_rot_scale", default=None)
        if human_mode == "toggle" else None,
        "intervention_criteria": str(OmegaConf.select(cfg, "hitl.intervention_criteria", default=None))
        if human_mode == "simulated" else None,  # only simulated mode uses a criterion
        "store_only_human": store_only_human,
        "keep_only_hitl_rollouts": keep_only_hitl,
        "n_action_steps": n_exec,
        "chunk_size": OmegaConf.select(cfg, "training.chunk_size", default=None),
        "normalize_lowdim_obs": normalize_lowdim,
        "obs_are_raw": True,  # low-dim obs were un-normalized back to raw before writing
        "remove_obs_keys": list(remove_obs_keys),
        "intervention_labels": {"policy": 0, "human": 1, "offline": LABEL_OFFLINE},
        "num_attempts": attempt,
        "num_successful": num_success,
    }
    stats = _write_h5(
        online_buffer,
        output_path,
        lowdim_stats=lowdim_stats,
        action_min=action_min,
        action_max=action_max,
        env_args=env_args,
        meta_extra=meta_extra,
    )
    logger.success(
        f"Wrote {stats['num_demos']} ({attempt} attempts) demos / {stats['total_transitions']} transitions "
        f"({stats['intervention_transitions']} human, {stats['intervention_fraction']:.1%}) to {output_path}"
    )


if __name__ == "__main__":
    main()
