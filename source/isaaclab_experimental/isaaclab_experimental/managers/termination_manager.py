# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Termination manager for computing done signals for a given world (experimental, Warp-first).

This file mirrors `isaaclab.managers.termination_manager` but switches to a Warp-first,
CUDA-graph-friendly implementation:

- Term functions write into pre-allocated Warp buffers (no per-step torch returns).
- All per-env termination buffers are persistent Warp arrays with torch views at the boundary.
- No data-dependent indexing (e.g. `nonzero`) inside `compute()`; subset updates use masks/kernels.
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from prettytable import PrettyTable
from typing import TYPE_CHECKING

import warp as wp

from isaaclab.managers.manager_base import ManagerBase, ManagerTermBase

from .manager_term_cfg import TerminationTermCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


@wp.kernel
def _termination_pre_compute_reset(
    term_dones: wp.array(dtype=wp.bool, ndim=2),
    truncated: wp.array(dtype=wp.bool),
    terminated: wp.array(dtype=wp.bool),
    dones: wp.array(dtype=wp.bool),
):
    """Reset per-step termination buffers.

    Launched with dim = (num_envs,) to reset per-env flags and clear the corresponding row in `term_dones`.
    This works even when `term_dones.shape[1] == 0` (no terms).
    """
    env_id = wp.tid()
    truncated[env_id] = False
    terminated[env_id] = False
    dones[env_id] = False
    for term_idx in range(term_dones.shape[1]):
        term_dones[env_id, term_idx] = False


@wp.kernel
def _termination_finalize(
    term_dones: wp.array(dtype=wp.bool, ndim=2),
    term_is_time_out: wp.array(dtype=wp.bool),
    truncated: wp.array(dtype=wp.bool),
    terminated: wp.array(dtype=wp.bool),
    dones: wp.array(dtype=wp.bool),
    last_episode_dones: wp.array(dtype=wp.bool, ndim=2),
):
    """Finalize termination flags and update last-episode term flags (single kernel).

    This kernel:
    - reduces `term_dones` into `truncated`, `terminated`, and `dones`
    - for envs where `dones=True`, copies the current `term_dones` row into `last_episode_dones`
      (matching the stable manager's behavior).
    """
    env_id = wp.tid()

    trunc = bool(False)
    term = bool(False)
    for term_idx in range(term_dones.shape[1]):
        v = term_dones[env_id, term_idx]
        if v:
            if term_is_time_out[term_idx]:
                trunc = True
            else:
                term = True

    done = trunc or term
    truncated[env_id] = trunc
    terminated[env_id] = term
    dones[env_id] = done

    if done:
        for term_idx in range(term_dones.shape[1]):
            last_episode_dones[env_id, term_idx] = term_dones[env_id, term_idx]


@wp.kernel
def _mask_reset_count_and_sums(
    # input
    env_mask: wp.array(dtype=wp.bool),
    last_episode_dones: wp.array(dtype=wp.bool, ndim=2),
    # input/output
    out_count: wp.array(dtype=wp.int32),
    out_sums: wp.array(dtype=wp.int32),
):
    """Accumulate selected-env per-term counts and selected-env count.

    Notes:
    - `out_count` is a scalar array of shape (1,).
    - `out_sums` has shape (num_terms,).
    """
    env_id = wp.tid()
    if env_mask[env_id]:
        wp.atomic_add(out_count, 0, wp.int32(1))
        for term_idx in range(last_episode_dones.shape[1]):
            if last_episode_dones[env_id, term_idx]:
                wp.atomic_add(out_sums, term_idx, wp.int32(1))


@wp.kernel
def _mask_reset_finalize_means(
    # input
    count: wp.array(dtype=wp.int32),
    sums: wp.array(dtype=wp.int32),
    # output
    out_means: wp.array(dtype=wp.float32),
):
    """Compute per-term means = sums / count (zero-safe)."""
    term_idx = wp.tid()
    n = count[0]
    if n > 0:
        out_means[term_idx] = wp.float32(sums[term_idx]) / wp.float32(n)
    else:
        out_means[term_idx] = wp.float32(0.0)


class TerminationManager(ManagerBase):
    """Manager for computing done signals for a given world (Warp-first).

    The termination manager computes the termination signal (also called dones) as a combination
    of termination terms. Each termination term is a function which takes the environment and a
    pre-allocated Warp boolean output buffer and fills it with per-env termination flags.
    """

    _env: ManagerBasedRLEnv
    """The environment instance."""

    def __init__(self, cfg: object, env: ManagerBasedRLEnv):
        # create buffers to parse and store terms
        self._term_names: list[str] = list()
        self._term_cfgs: list[TerminationTermCfg] = list()
        self._class_term_cfgs: list[TerminationTermCfg] = list()

        # call the base class constructor (this will parse the terms config)
        super().__init__(cfg, env)

        self._term_name_to_term_idx = {name: i for i, name in enumerate(self._term_names)}

        # persistent buffers (Warp)
        num_terms = len(self._term_names)
        self._term_dones_wp = wp.zeros((self.num_envs, num_terms), dtype=wp.bool, device=self.device)
        self._last_episode_dones_wp = wp.zeros((self.num_envs, num_terms), dtype=wp.bool, device=self.device)
        self._truncated_wp = wp.zeros((self.num_envs,), dtype=wp.bool, device=self.device)
        self._terminated_wp = wp.zeros((self.num_envs,), dtype=wp.bool, device=self.device)
        self._dones_wp = wp.zeros((self.num_envs,), dtype=wp.bool, device=self.device)

        # per-term flags indicating if a term is a timeout (Warp)
        self._term_is_time_out_wp = wp.array(
            [bool(term_cfg.time_out) for term_cfg in self._term_cfgs], dtype=wp.bool, device=self.device
        )

        # per-term output buffers are views into the columns of `_term_dones_wp` (Warp).
        # This avoids per-term temporary outputs and a per-term "store" kernel.
        # TODO: Investigate performance diff whether it should using row as per env or per term
        self._term_out_views_wp: list[wp.array] = []
        if num_terms > 0:
            row_stride = self._term_dones_wp.strides[0]
            col_stride = self._term_dones_wp.strides[1]
            base_ptr = self._term_dones_wp.ptr
            for term_idx, term_cfg in enumerate(self._term_cfgs):
                out_view = wp.array(
                    ptr=base_ptr + term_idx * col_stride,
                    dtype=wp.bool,
                    shape=(self.num_envs,),
                    strides=(row_stride,),
                    device=self.device,
                )
                self._term_out_views_wp.append(out_view)
                term_cfg.out = out_view

        # torch tensor views (persistent)
        self._term_dones_tensor_view = wp.to_torch(self._term_dones_wp)
        self._last_episode_dones_tensor_view = wp.to_torch(self._last_episode_dones_wp)
        self._truncated_tensor_view = wp.to_torch(self._truncated_wp)
        self._terminated_tensor_view = wp.to_torch(self._terminated_wp)
        self._dones_tensor_view = wp.to_torch(self._dones_wp)

        # Persistent buffers for reset-time logging (mask-based; torch-free).
        self._mask_reset_count_wp = wp.zeros((1,), dtype=wp.int32, device=self.device)
        self._mask_reset_sums_wp = wp.zeros((num_terms,), dtype=wp.int32, device=self.device)
        self._mask_reset_means_wp = wp.zeros((num_terms,), dtype=wp.float32, device=self.device)
        self._mask_reset_means_torch_view = wp.to_torch(self._mask_reset_means_wp)
        # Pre-allocated extras dict with stable torch views.
        self.episode_termination_extras: dict[str, torch.Tensor] = {
            f"Episode_Termination/{term_name}": self._mask_reset_means_torch_view[i]
            for i, term_name in enumerate(self._term_names)
        }

    def __str__(self) -> str:
        """Returns: A string representation for termination manager."""
        msg = f"<TerminationManager> contains {len(self._term_names)} active terms.\n"

        # create table for term information
        table = PrettyTable()
        table.title = "Active Termination Terms"
        table.field_names = ["Index", "Name", "Time Out"]
        # set alignment of table columns
        table.align["Name"] = "l"
        # add info on each term
        for index, (name, term_cfg) in enumerate(zip(self._term_names, self._term_cfgs)):
            table.add_row([index, name, term_cfg.time_out])
        # convert table to string
        msg += table.get_string()
        msg += "\n"

        return msg

    """
    Properties.
    """

    @property
    def active_terms(self) -> list[str]:
        """Name of active termination terms."""
        return self._term_names

    @property
    def dones(self) -> torch.Tensor:
        """The net termination signal. Shape is (num_envs,)."""
        return self._dones_tensor_view

    @property
    def time_outs(self) -> torch.Tensor:
        """The timeout signal (reaching max episode length). Shape is (num_envs,)."""
        return self._truncated_tensor_view

    @property
    def terminated(self) -> torch.Tensor:
        """The terminated signal (reaching a terminal state). Shape is (num_envs,)."""
        return self._terminated_tensor_view

    """
    Operations.
    """

    def reset(self, *, env_mask: wp.array) -> dict[str, torch.Tensor]:
        """Return per-term termination frequencies (means) for selected envs and reset term state.

        Capturable contract:
        - Selection is **mask-only**: `env_mask` must be a Warp boolean mask (shape ``(num_envs,)``).
        - No torch math / reductions or allocations inside reset: stats are computed via Warp kernels into persistent buffers.

        Args:
            env_mask: Warp boolean mask selecting envs to include in logging/reset.

        Returns:
            A dictionary mapping ``Episode_Termination/<term_name>`` to stable torch views of scalar buffers.
        """
        if not isinstance(env_mask, wp.array):
            raise TypeError(f"env_mask must be a wp.array (got {type(env_mask)}).")
        if env_mask.dtype != wp.bool:
            raise TypeError(f"env_mask must have dtype wp.bool (got {env_mask.dtype}).")
        if env_mask.shape[0] != self.num_envs:
            raise ValueError(f"env_mask must have shape ({self.num_envs},) (got {env_mask.shape}).")

        # --- Compute stats (Warp kernels; fixed shapes; persistent outputs) ---
        self._mask_reset_count_wp.zero_()
        self._mask_reset_sums_wp.fill_(0)

        wp.launch(
            kernel=_mask_reset_count_and_sums,
            dim=self.num_envs,
            inputs=[env_mask, self._last_episode_dones_wp, self._mask_reset_count_wp, self._mask_reset_sums_wp],
            device=self.device,
        )
        if self._mask_reset_means_wp.shape[0] > 0:
            wp.launch(
                kernel=_mask_reset_finalize_means,
                dim=self._mask_reset_means_wp.shape[0],
                inputs=[self._mask_reset_count_wp, self._mask_reset_sums_wp, self._mask_reset_means_wp],
                device=self.device,
            )

        # --- Reset all the class-based terms (if any) ---
        for term_cfg in self._class_term_cfgs:
            # Mask-based reset required for capture-friendly subset operations.
            term_cfg.func.reset(env_mask=env_mask)

        return self.episode_termination_extras

    def compute(self) -> wp.array:
        """Computes the termination signal as union of individual terms.

        Returns:
            The combined termination signal of shape (num_envs,).
        """
        # reset computation (Warp buffers) in a single kernel launch
        wp.launch(
            kernel=_termination_pre_compute_reset,
            dim=self.num_envs,
            inputs=[self._term_dones_wp, self._truncated_wp, self._terminated_wp, self._dones_wp],
            device=self.device,
        )

        # iterate over all the termination terms (fixed list; per-term math is Warp)
        for term_cfg in self._term_cfgs:
            term_cfg.func(self._env, term_cfg.out, **term_cfg.params)

        # finalize dones and update last-episode term flags (single kernel launch)
        wp.launch(
            kernel=_termination_finalize,
            dim=self.num_envs,
            inputs=[
                self._term_dones_wp,
                self._term_is_time_out_wp,
                self._truncated_wp,
                self._terminated_wp,
                self._dones_wp,
                self._last_episode_dones_wp,
            ],
            device=self.device,
        )

        return self._dones_wp

    def get_term(self, name: str) -> torch.Tensor:
        """Returns the termination term value at current step with the specified name.

        Returns:
            The corresponding termination term value. Shape is (num_envs,).
        """
        return self._term_dones_tensor_view[:, self._term_name_to_term_idx[name]]

    def get_active_iterable_terms(self, env_idx: int) -> Sequence[tuple[str, Sequence[float]]]:
        """Returns the active terms as iterable sequence of tuples for debug/inspection."""
        terms = []
        for i, key in enumerate(self._term_names):
            terms.append((key, [self._term_dones_tensor_view[env_idx, i].float().cpu().item()]))
        return terms

    """
    Helper functions.
    """

    def _prepare_terms(self):
        # check if config is dict already
        if isinstance(self.cfg, dict):
            cfg_items = self.cfg.items()
        else:
            cfg_items = self.cfg.__dict__.items()
        # iterate over all the terms
        for term_name, term_cfg in cfg_items:
            # check for non config
            if term_cfg is None:
                continue
            # check for valid config type
            if not isinstance(term_cfg, TerminationTermCfg):
                raise TypeError(
                    f"Configuration for the term '{term_name}' is not of type TerminationTermCfg."
                    f" Received: '{type(term_cfg)}'."
                )
            # resolve common parameters (env, out)
            self._resolve_common_term_cfg(term_name, term_cfg, min_argc=2)
            # add function to list
            self._term_names.append(term_name)
            self._term_cfgs.append(term_cfg)
            # check if the term is a class
            if isinstance(term_cfg.func, ManagerTermBase):
                self._class_term_cfgs.append(term_cfg)
