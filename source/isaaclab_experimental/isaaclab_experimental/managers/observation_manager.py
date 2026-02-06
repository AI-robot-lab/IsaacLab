# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation manager for computing observation signals for a given world (experimental, Warp-first).

This file provides a CUDA-graph-friendly observation manager intended for the experimental
Warp-first environment stack. The core differences from the stable observation manager are:

- Observation term functions follow a Warp-first signature and **write** into pre-allocated Warp buffers:
  ``func(env, out, **params) -> None``
- Group outputs are pre-allocated once and exposed as stable torch views.
- Optional clip/scale post-processing is performed via Warp kernels (no per-step torch ops).

Note: Noise is intentionally **not** implemented in the manager for the first version. If noise is
required, implement it explicitly as an observation MDP term.

Scope: minimal support to run the experimental manager-based Cartpole task (policy vector observations).
"""

from __future__ import annotations

import inspect
import torch
from collections.abc import Sequence
from prettytable import PrettyTable
from typing import TYPE_CHECKING, Any

import warp as wp

from isaaclab.managers.manager_base import ManagerBase, ManagerTermBase

from .manager_term_cfg import ObservationGroupCfg, ObservationTermCfg
from .scene_entity_cfg import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


@wp.kernel
def _apply_clip(out: wp.array(dtype=wp.float32, ndim=2), clip_lo: wp.float32, clip_hi: wp.float32):
    env_id = wp.tid()
    for j in range(out.shape[1]):
        out[env_id, j] = wp.clamp(out[env_id, j], clip_lo, clip_hi)


@wp.kernel
def _apply_scale(out: wp.array(dtype=wp.float32, ndim=2), scale: wp.array(dtype=wp.float32)):
    env_id = wp.tid()
    for j in range(out.shape[1]):
        out[env_id, j] = out[env_id, j] * scale[j]


def _resolve_scale_vector(value: Any, dim: int, device: str) -> torch.Tensor:
    """Resolve scale into a (dim,) float32 tensor (defaults to ones)."""
    if value is None:
        return torch.ones((dim,), device=device, dtype=torch.float32)
    if isinstance(value, torch.Tensor):
        t = value.to(device=device, dtype=torch.float32)
        if t.numel() == 1:
            return t.reshape(1).repeat(dim)
        if t.numel() == dim:
            return t.reshape(dim)
        raise ValueError(f"Expected scale tensor with numel=1 or numel={dim}, got {t.numel()}.")
    if isinstance(value, (float, int)):
        return torch.full((dim,), float(value), device=device, dtype=torch.float32)
    if isinstance(value, (tuple, list)):
        if len(value) != dim:
            raise ValueError(f"Expected scale length {dim}, got {len(value)}.")
        return torch.tensor(value, device=device, dtype=torch.float32)
    raise TypeError(f"Unsupported scale type: {type(value)}")


class ObservationManager(ManagerBase):
    """Manager for computing observation signals (Warp-first, CUDA-graph-friendly)."""

    _env: ManagerBasedEnv

    def __init__(self, cfg: object, env: ManagerBasedEnv):
        if cfg is None:
            raise ValueError("Observation manager configuration is None. Please provide a valid configuration.")
        super().__init__(cfg, env)

        # compute group dims (concatenated policy vectors) and allocate persistent buffers
        self._group_obs_dim: dict[str, tuple[int, ...] | list[tuple[int, ...]]] = dict()
        self._group_out_wp: dict[str, wp.array] = {}
        self._group_out_torch: dict[str, torch.Tensor] = {}
        self._obs_buffer: dict[str, torch.Tensor | dict[str, torch.Tensor]] | None = None

        for group_name, term_dims in self._group_obs_term_dim.items():
            if not self._group_obs_concatenate[group_name]:
                raise RuntimeError(
                    "Warp-first ObservationManager currently supports only concatenated observation groups."
                )
            # term_dims are (D,) for each term; group dim is sum of D.
            total = int(sum(d[0] for d in term_dims))
            self._group_obs_dim[group_name] = (total,)
            out_wp = wp.zeros((self.num_envs, total), dtype=wp.float32, device=self.device)
            self._group_out_wp[group_name] = out_wp
            self._group_out_torch[group_name] = wp.to_torch(out_wp)

            # create per-term views (contiguous slices on last dim) and attach to term cfgs
            base_ptr = out_wp.ptr
            row_stride = out_wp.strides[0]
            col_stride = out_wp.strides[1]
            start = 0
            for term_cfg, dims in zip(self._group_obs_term_cfgs[group_name], term_dims):
                term_dim = int(dims[0])
                out_view = wp.array(
                    ptr=base_ptr + start * col_stride,
                    dtype=wp.float32,
                    shape=(self.num_envs, term_dim),
                    strides=(row_stride, col_stride),
                    device=self.device,
                )
                term_cfg.out = out_view
                start += term_dim

        # Allocate per-term post-processing buffers (scale vectors, clip settings).
        # These are fixed for a given config and thus safe for capture.
        self._prepare_postproc_buffers()

    def __str__(self) -> str:
        msg = f"<ObservationManager (Warp-first)> contains {len(self._group_obs_term_names)} groups.\n"
        for group_name, group_dim in self._group_obs_dim.items():
            table = PrettyTable()
            table.title = f"Active Observation Terms in Group: '{group_name}' (shape: {group_dim})"
            table.field_names = ["Index", "Name", "Dim"]
            table.align["Name"] = "l"
            for idx, (name, dims) in enumerate(
                zip(self._group_obs_term_names[group_name], self._group_obs_term_dim[group_name])
            ):
                table.add_row([idx, name, dims[0]])
            msg += table.get_string()
            msg += "\n"
        return msg

    @property
    def active_terms(self) -> dict[str, list[str]]:
        return self._group_obs_term_names

    @property
    def group_obs_dim(self) -> dict[str, tuple[int, ...] | list[tuple[int, ...]]]:
        return self._group_obs_dim

    @property
    def group_obs_term_dim(self) -> dict[str, list[tuple[int, ...]]]:
        return self._group_obs_term_dim

    @property
    def group_obs_concatenate(self) -> dict[str, bool]:
        return self._group_obs_concatenate

    @property
    def get_IO_descriptors(self, group_names_to_export: list[str] = ["policy"]):
        """Export IO descriptors via stable torch-return MDP observation functions (inspect-only)."""
        import importlib

        obs_mod = importlib.import_module("isaaclab.envs.mdp.observations")
        group_data: dict[str, list[dict[str, Any]]] = {}

        # Collect raw descriptor dicts (plus overloads), then format like the stable manager.
        for group_name in self._group_obs_term_names:
            group_data[group_name] = []
            if group_name not in group_names_to_export:
                continue
            for term_name, term_cfg in zip(
                self._group_obs_term_names[group_name], self._group_obs_term_cfgs[group_name]
            ):
                stable_fn = getattr(obs_mod, getattr(term_cfg.func, "__name__", term_name), None)
                if stable_fn is None or not callable(stable_fn) or not getattr(stable_fn, "_has_descriptor", False):
                    continue
                try:
                    stable_fn(self._env, **term_cfg.params, inspect=True)
                    desc = stable_fn._descriptor.__dict__.copy()
                    overloads = {}
                    for k in ["modifiers", "clip", "scale", "history_length", "flatten_history_dim"]:
                        if hasattr(term_cfg, k):
                            overloads[k] = getattr(term_cfg, k)
                    desc.update(overloads)
                    group_data[group_name].append(desc)
                except Exception as e:
                    print(f"Error getting IO descriptor for term '{term_name}' in group '{group_name}': {e}")

        formatted_data: dict[str, list[dict[str, Any]]] = {}
        for group_name, data in group_data.items():
            if group_name not in group_names_to_export:
                continue
            formatted_data[group_name] = []
            for item in data:
                name = item.pop("name")
                extras = item.pop("extras", {})
                formatted_item = {"name": name, "overloads": {}, "extras": extras}
                for k, v in item.items():
                    if isinstance(v, tuple):
                        v = list(v)
                    if isinstance(v, torch.Tensor):
                        v = v.detach().cpu().numpy().tolist()
                    if k in ["scale", "clip", "history_length", "flatten_history_dim"]:
                        formatted_item["overloads"][k] = v
                    elif k in ["modifiers", "description", "units"]:
                        formatted_item["extras"][k] = v
                    else:
                        formatted_item[k] = v
                formatted_data[group_name].append(formatted_item)
        return formatted_data

    def reset(self, env_ids: Sequence[int] | None = None, env_mask: wp.array | None = None) -> dict[str, float]:
        # No stateful terms/history yet in the minimal Warp-first manager.
        return {}

    def compute(self, update_history: bool = False) -> dict[str, torch.Tensor]:
        if self._obs_buffer is None:
            self._obs_buffer = {k: v for k, v in self._group_out_torch.items()}
        for group_name in self._group_obs_term_names:
            self.compute_group(group_name, update_history=update_history)
        return self._obs_buffer

    def compute_group(self, group_name: str, update_history: bool = False) -> torch.Tensor:
        if group_name not in self._group_obs_term_names:
            raise ValueError(
                f"Unable to find the group '{group_name}' in the observation manager."
                f" Available groups are: {list(self._group_obs_term_names.keys())}"
            )
        # evaluate terms (fixed list, fixed shapes)
        for term_name, term_cfg in zip(self._group_obs_term_names[group_name], self._group_obs_term_cfgs[group_name]):
            term_cfg.func(self._env, term_cfg.out, **term_cfg.params)
            # post-processing (minimal v1): clip then scale, via separate kernels
            if getattr(term_cfg, "_do_clip", False):
                wp.launch(
                    kernel=_apply_clip,
                    dim=self.num_envs,
                    inputs=[
                        term_cfg.out,
                        float(getattr(term_cfg, "_clip_lo", 0.0)),
                        float(getattr(term_cfg, "_clip_hi", 0.0)),
                    ],
                    device=self.device,
                )
            if not bool(getattr(term_cfg, "_scale_is_identity", True)):
                wp.launch(
                    kernel=_apply_scale,
                    dim=self.num_envs,
                    inputs=[term_cfg.out, term_cfg._scale_wp],
                    device=self.device,
                )
        return self._group_out_torch[group_name]

    def get_active_iterable_terms(self, env_idx: int) -> Sequence[tuple[str, Sequence[float]]]:
        terms = []
        if self._obs_buffer is None:
            self.compute()
        obs_buffer = self._obs_buffer or {}
        for group_name, group_tensor in obs_buffer.items():
            data = group_tensor
            # flattened layout: terms are concatenated in-order
            idx = 0
            for name, dims in zip(self._group_obs_term_names[group_name], self._group_obs_term_dim[group_name]):
                d = int(dims[0])
                term_slice = data[env_idx, idx : idx + d]
                terms.append((group_name + "-" + name, term_slice.detach().cpu().tolist()))
                idx += d
        return terms

    # ---------------------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------------------

    def _prepare_terms(self):
        # group buffers
        self._group_obs_term_names: dict[str, list[str]] = {}
        self._group_obs_term_dim: dict[str, list[tuple[int, ...]]] = {}
        self._group_obs_term_cfgs: dict[str, list[ObservationTermCfg]] = {}
        self._group_obs_class_term_cfgs: dict[str, list[ObservationTermCfg]] = {}
        self._group_obs_concatenate: dict[str, bool] = {}
        self._group_obs_concatenate_dim: dict[str, int] = {}

        # require simulation running (same reason as stable manager)
        if not self._env.sim.is_playing():
            raise RuntimeError(
                "Simulation is not playing. Warp-first ObservationManager requires the simulation to be playing."
            )

        group_cfg_items = self.cfg.items() if isinstance(self.cfg, dict) else self.cfg.__dict__.items()
        for group_name, group_cfg in group_cfg_items:
            if group_cfg is None:
                continue
            if not isinstance(group_cfg, ObservationGroupCfg):
                raise TypeError(
                    f"Observation group '{group_name}' is not of type 'ObservationGroupCfg'."
                    f" Received: '{type(group_cfg)}'."
                )

            self._group_obs_term_names[group_name] = []
            self._group_obs_term_dim[group_name] = []
            self._group_obs_term_cfgs[group_name] = []
            self._group_obs_class_term_cfgs[group_name] = []
            self._group_obs_concatenate[group_name] = group_cfg.concatenate_terms
            self._group_obs_concatenate_dim[group_name] = group_cfg.concatenate_dim

            # disable corruption if group says so (matches stable behavior)
            enable_corruption = bool(getattr(group_cfg, "enable_corruption", False))

            term_items = group_cfg.items() if isinstance(group_cfg, dict) else group_cfg.__dict__.items()
            for term_name, term_cfg in term_items:
                if term_name in [
                    "enable_corruption",
                    "concatenate_terms",
                    "history_length",
                    "flatten_history_dim",
                    "concatenate_dim",
                ]:
                    continue
                if term_cfg is None:
                    continue
                if not isinstance(term_cfg, ObservationTermCfg):
                    raise TypeError(
                        f"Configuration for the term '{term_name}' is not of type ObservationTermCfg."
                        f" Received: '{type(term_cfg)}'."
                    )

                # resolve term cfg: Warp-first signature is (env, out, **params)
                self._resolve_common_term_cfg(f"{group_name}/{term_name}", term_cfg, min_argc=2)

                # group corruption setting overrides per-term noise
                if not enable_corruption:
                    term_cfg.noise = None

                # infer term dim (Cartpole-focused: joint vector terms)
                term_dim = self._infer_term_dim_scalar(term_cfg)
                self._group_obs_term_names[group_name].append(term_name)
                self._group_obs_term_cfgs[group_name].append(term_cfg)
                self._group_obs_term_dim[group_name].append((term_dim,))

                if isinstance(term_cfg.func, ManagerTermBase):
                    self._group_obs_class_term_cfgs[group_name].append(term_cfg)

    def _infer_term_dim_scalar(self, term_cfg: ObservationTermCfg) -> int:
        """Infer (D,) using scalar scene info (no term execution)."""
        # try explicit param first
        asset_cfg = term_cfg.params.get("asset_cfg")
        if asset_cfg is None:
            # TODO(jichuanh): This is a hack to get the default asset configuration.
            # Fall back to the callable's default value (common: SceneEntityCfg("robot")).
            try:
                func = term_cfg.func.__call__ if isinstance(term_cfg.func, ManagerTermBase) else term_cfg.func
                asset_param = inspect.signature(func).parameters.get("asset_cfg")
                if asset_param is not None and asset_param.default is not inspect.Parameter.empty:
                    asset_cfg = asset_param.default
            except (TypeError, ValueError):
                asset_cfg = None
            if asset_cfg is None:
                asset_cfg = SceneEntityCfg("robot")
        # resolve selection
        asset = self._env.scene[asset_cfg.name]
        joint_ids_wp = getattr(asset_cfg, "joint_ids_wp", None)
        if joint_ids_wp is not None:
            return int(joint_ids_wp.shape[0])
        joint_ids = getattr(asset_cfg, "joint_ids", slice(None))
        if isinstance(joint_ids, slice):
            return int(getattr(asset, "num_joints", wp.to_torch(asset.data.joint_pos).shape[1]))
        return int(len(joint_ids))

    def _prepare_postproc_buffers(self) -> None:
        """Resolve per-term clip/scale params into persistent Warp buffers."""
        for group_name in self._group_obs_term_names:
            for term_name, term_cfg, dims in zip(
                self._group_obs_term_names[group_name],
                self._group_obs_term_cfgs[group_name],
                self._group_obs_term_dim[group_name],
            ):
                term_dim = int(dims[0])

                # scale vector (always exists; identity unless configured)
                scale_t = _resolve_scale_vector(getattr(term_cfg, "scale", None), term_dim, self.device)
                # Keep the torch tensor alive and store a Warp view to it.
                # This avoids extra copies and keeps pointers stable for capture.
                term_cfg._scale_torch = scale_t
                term_cfg._scale_wp = wp.from_torch(term_cfg._scale_torch, dtype=wp.float32)
                term_cfg._scale_is_identity = bool(torch.allclose(scale_t, torch.ones_like(scale_t)))

                # clip
                clip = getattr(term_cfg, "clip", None)
                if clip is None:
                    term_cfg._do_clip = False
                    term_cfg._clip_lo = float(0.0)
                    term_cfg._clip_hi = float(0.0)
                else:
                    term_cfg._do_clip = True
                    term_cfg._clip_lo = float(clip[0])
                    term_cfg._clip_hi = float(clip[1])
                # noise not supported in v1 (keep the config field, but reject non-None)
                if getattr(term_cfg, "noise", None) is not None:
                    raise RuntimeError(
                        f"Noise is not supported in Warp-first ObservationManager (term '{term_name}'). "
                        "Implement noise explicitly as a separate observation MDP term."
                    )
