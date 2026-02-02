# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward manager for computing reward signals for a given world.

This file is a copy of `isaaclab.managers.reward_manager` placed under
`isaaclab_experimental` so it can evolve independently.
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from prettytable import PrettyTable
from typing import TYPE_CHECKING

import warp as wp

from isaaclab.managers.manager_base import ManagerBase, ManagerTermBase

from .manager_term_cfg import RewardTermCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


@wp.kernel
def _sum_scaled_selected(
    values: wp.array(dtype=wp.float32), env_ids: wp.array(dtype=wp.int64), out: wp.array(dtype=wp.float32), scale: float
):
    i = wp.tid()
    idx = wp.int32(env_ids[i])
    wp.atomic_add(out, 0, values[idx] * scale)


@wp.kernel
def _zero_selected(values: wp.array(dtype=wp.float32), env_ids: wp.array(dtype=wp.int64)):
    i = wp.tid()
    idx = wp.int32(env_ids[i])
    values[idx] = 0.0


@wp.kernel
def _reward_finalize(
    term_outs: wp.array(dtype=wp.float32, ndim=2),
    term_weights: wp.array(dtype=wp.float32),
    reward_buf: wp.array(dtype=wp.float32),
    episode_sums: wp.array(dtype=wp.float32, ndim=2),
    step_reward: wp.array(dtype=wp.float32, ndim=2),
    dt: float,
):
    env_id = wp.tid()

    total = wp.float32(0.0)
    for term_idx in range(term_outs.shape[0]):
        weight = term_weights[term_idx]
        if weight != 0.0:
            raw = term_outs[term_idx, env_id]
            weighted = raw * weight
            # store weighted reward rate (matches old: value/dt)
            step_reward[env_id, term_idx] = weighted
            val = weighted * dt
            total += val
            episode_sums[term_idx, env_id] += val

    reward_buf[env_id] = total


@wp.kernel
def _reward_pre_compute_reset(
    reward_buf: wp.array(dtype=wp.float32),
    step_reward: wp.array(dtype=wp.float32, ndim=2),
    term_outs: wp.array(dtype=wp.float32, ndim=2),
):
    """Reset per-step reward buffers.

    Launched with dim = (num_envs,) to reset `reward_buf` and clear the corresponding row in `step_reward`.
    This works even when `step_reward.shape[1] == 0` (no terms).
    """
    env_id = wp.tid()
    reward_buf[env_id] = 0.0
    for term_idx in range(term_outs.shape[0]):
        step_reward[env_id, term_idx] = 0.0
        term_outs[term_idx, env_id] = 0.0


class RewardManager(ManagerBase):
    """Manager for computing reward signals for a given world.

    The reward manager computes the total reward as a sum of the weighted reward terms. The reward
    terms are parsed from a nested config class containing the reward manger's settings and reward
    terms configuration.

    The reward terms are parsed from a config class containing the manager's settings and each term's
    parameters. Each reward term should instantiate the :class:`RewardTermCfg` class.

    .. note::

        The reward manager multiplies the reward term's ``weight``  with the time-step interval ``dt``
        of the environment. This is done to ensure that the computed reward terms are balanced with
        respect to the chosen time-step interval in the environment.

    """

    _env: ManagerBasedRLEnv
    """The environment instance."""

    def __init__(self, cfg: object, env: ManagerBasedRLEnv):
        """Initialize the reward manager.

        Args:
            cfg: The configuration object or dictionary (``dict[str, RewardTermCfg]``).
            env: The environment instance.
        """

        # create buffers to parse and store terms
        self._term_names: list[str] = list()
        self._term_cfgs: list[RewardTermCfg] = list()
        self._class_term_cfgs: list[RewardTermCfg] = list()

        # call the base class constructor (this will parse the terms config)
        super().__init__(cfg, env)
        self._term_name_to_term_idx = {name: i for i, name in enumerate(self._term_names)}

        num_terms = len(self._term_names)

        # persistent term output buffer (raw, unweighted) laid out as (term, env) for contiguous per-term ops
        self._term_outs_wp = wp.zeros((num_terms, self.num_envs), dtype=wp.float32, device=self.device)
        # per-term output buffers are views into rows of `_term_outs_wp` (Warp)
        self._term_out_views_wp: list[wp.array] = []
        if num_terms > 0:
            row_stride = self._term_outs_wp.strides[0]
            col_stride = self._term_outs_wp.strides[1]
            base_ptr = self._term_outs_wp.ptr
            for term_idx, term_cfg in enumerate(self._term_cfgs):
                out_view = wp.array(
                    ptr=base_ptr + term_idx * row_stride,
                    dtype=wp.float32,
                    shape=(self.num_envs,),
                    strides=(col_stride,),
                    device=self.device,
                )
                self._term_out_views_wp.append(out_view)
                term_cfg.out = out_view

        # prepare extra info to store individual reward term information (warp buffers)
        self._episode_sums_wp = wp.zeros((num_terms, self.num_envs), dtype=wp.float32, device=self.device)
        self._episode_sum_views_wp: dict[str, wp.array] = {}
        if num_terms > 0:
            row_stride = self._episode_sums_wp.strides[0]
            col_stride = self._episode_sums_wp.strides[1]
            base_ptr = self._episode_sums_wp.ptr
            for term_idx, term_name in enumerate(self._term_names):
                sum_view = wp.array(
                    ptr=base_ptr + term_idx * row_stride,
                    dtype=wp.float32,
                    shape=(self.num_envs,),
                    strides=(col_stride,),
                    device=self.device,
                )
                self._episode_sum_views_wp[term_name] = sum_view
        # per-env reward buffer (Warp)
        self._reward_wp = wp.zeros((self.num_envs,), dtype=wp.float32, device=self.device)

        # buffer which stores the current step reward rate for each term for each environment (warp buffer)
        self._step_reward_wp = wp.zeros((self.num_envs, num_terms), dtype=wp.float32, device=self.device)

        # per-term weights stored on-device for single-kernel accumulation
        self._term_weights_wp = wp.array(
            [float(term_cfg.weight) for term_cfg in self._term_cfgs], dtype=wp.float32, device=self.device
        )

        # persistent "all env ids" buffer for reset() reductions (warp buffer)
        self._all_env_ids_wp = wp.array(list(range(self.num_envs)), dtype=wp.int64, device=self.device)

        # per-term scalar buffers used for reset-time logging (warp buffers)
        self._episode_sum_avg_wp = {}
        for term_name in self._term_names:
            self._episode_sum_avg_wp[term_name] = wp.zeros((1,), dtype=wp.float32, device=self.device)

        # persistent torch tensor views (helpful for CUDA graph capture)
        self._reward_tensor_view = wp.to_torch(self._reward_wp)
        self._step_reward_tensor_view = wp.to_torch(self._step_reward_wp)
        self._term_weights_tensor_view = wp.to_torch(self._term_weights_wp)

    def __str__(self) -> str:
        """Returns: A string representation for reward manager."""
        msg = f"<RewardManager> contains {len(self._term_names)} active terms.\n"

        # create table for term information
        table = PrettyTable()
        table.title = "Active Reward Terms"
        table.field_names = ["Index", "Name", "Weight"]
        # set alignment of table columns
        table.align["Name"] = "l"
        table.align["Weight"] = "r"
        # add info on each term
        for index, (name, term_cfg) in enumerate(zip(self._term_names, self._term_cfgs)):
            table.add_row([index, name, term_cfg.weight])
        # convert table to string
        msg += table.get_string()
        msg += "\n"

        return msg

    """
    Properties.
    """

    @property
    def active_terms(self) -> list[str]:
        """Name of active reward terms."""
        return self._term_names

    """
    Operations.
    """

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        """Returns the episodic sum of individual reward terms.

        Args:
            env_ids: The environment ids for which the episodic sum of
                individual reward terms is to be returned. Defaults to all the environment ids.

        Returns:
            Dictionary of episodic sum of individual reward terms.
        """
        extras = {}

        # resolve env_ids into a warp array view (int64 to match torch nonzero dtype)
        if env_ids is None:
            env_ids_wp = self._all_env_ids_wp
            num_ids = self.num_envs
        elif isinstance(env_ids, torch.Tensor):
            env_ids_wp = wp.from_torch(env_ids, dtype=wp.int64)
            num_ids = int(env_ids.numel())
        else:
            env_ids_wp = wp.array(env_ids, dtype=wp.int64, device=self.device)
            num_ids = len(env_ids)

        # compute and reset episodic sums
        for key, episode_sum in self._episode_sum_views_wp.items():
            avg_scalar = self._episode_sum_avg_wp[key]
            avg_scalar.zero_()
            scale = 1.0 / (num_ids * self._env.max_episode_length_s)
            wp.launch(
                kernel=_sum_scaled_selected,
                dim=num_ids,
                inputs=[episode_sum, env_ids_wp, avg_scalar, scale],
                device=self.device,
            )
            wp.launch(kernel=_zero_selected, dim=num_ids, inputs=[episode_sum, env_ids_wp], device=self.device)

            extras["Episode_Reward/" + key] = wp.to_torch(avg_scalar)
        # reset all the reward terms
        for term_cfg in self._class_term_cfgs:
            term_cfg.func.reset(env_ids=env_ids)
        # return logged information
        return extras

    def compute(self, dt: float) -> torch.Tensor:
        """Computes the reward signal as a weighted sum of individual terms.

        This function calls each reward term managed by the class and adds them to compute the net
        reward signal. It also updates the episodic sums corresponding to individual reward terms.

        Args:
            dt: The time-step interval of the environment.

        Returns:
            The net reward signal of shape (num_envs,).
        """
        # TODO: Investigate performance diff between two .fill_ and kernel launch
        # reset computation (Warp buffers) in a single kernel launch
        wp.launch(
            kernel=_reward_pre_compute_reset,
            dim=self.num_envs,
            inputs=[self._reward_wp, self._step_reward_wp, self._term_outs_wp],
            device=self.device,
        )
        # iterate over all the reward terms (Python loop; per-term math is warp)
        for term_cfg in self._term_cfgs:
            # skip if weight is zero (kind of a micro-optimization)
            if term_cfg.weight == 0.0:
                continue
            # compute term into the persistent warp buffer (raw, unweighted)
            # NOTE: `out` is pre-zeroed every step by `_reward_pre_compute_reset`.
            term_cfg.func(self._env, term_cfg.out, **term_cfg.params)

        # update total reward, episodic sums and step rewards in a single kernel launch
        wp.launch(
            kernel=_reward_finalize,
            dim=self.num_envs,
            inputs=[
                self._term_outs_wp,
                self._term_weights_wp,
                self._reward_wp,
                self._episode_sums_wp,
                self._step_reward_wp,
                float(dt),
            ],
            device=self.device,
        )

        return self._reward_tensor_view

    """
    Operations - Term settings.
    """

    def set_term_cfg(self, term_name: str, cfg: RewardTermCfg):
        """Sets the configuration of the specified term into the manager.

        Args:
            term_name: The name of the reward term.
            cfg: The configuration for the reward term.

        Raises:
            ValueError: If the term name is not found.
        """
        if term_name not in self._term_names:
            raise ValueError(f"Reward term '{term_name}' not found.")
        # set the configuration (preserve the pre-allocated output view)
        term_idx = self._term_names.index(term_name)
        cfg.out = self._term_out_views_wp[term_idx]
        self._term_cfgs[term_idx] = cfg
        # keep on-device weights in sync (call this to update weights used in compute)
        self._term_weights_tensor_view[term_idx] = float(cfg.weight)

    def get_term_cfg(self, term_name: str) -> RewardTermCfg:
        """Gets the configuration for the specified term.

        Args:
            term_name: The name of the reward term.

        Returns:
            The configuration of the reward term.

        Raises:
            ValueError: If the term name is not found.
        """
        if term_name not in self._term_names:
            raise ValueError(f"Reward term '{term_name}' not found.")
        # return the configuration
        return self._term_cfgs[self._term_names.index(term_name)]

    def get_active_iterable_terms(self, env_idx: int) -> Sequence[tuple[str, Sequence[float]]]:
        """Returns the active terms as iterable sequence of tuples.

        The first element of the tuple is the name of the term and the second element is the raw value(s) of the term.

        Args:
            env_idx: The specific environment to pull the active terms from.

        Returns:
            The active terms.
        """
        terms = []
        step_reward_torch = self._step_reward_tensor_view
        for idx, name in enumerate(self._term_names):
            terms.append((name, [step_reward_torch[env_idx, idx].cpu().item()]))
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
            if not isinstance(term_cfg, RewardTermCfg):
                raise TypeError(
                    f"Configuration for the term '{term_name}' is not of type RewardTermCfg."
                    f" Received: '{type(term_cfg)}'."
                )
            # check for valid weight type
            if not isinstance(term_cfg.weight, (float, int)):
                raise TypeError(
                    f"Weight for the term '{term_name}' is not of type float or int."
                    f" Received: '{type(term_cfg.weight)}'."
                )
            # resolve common parameters
            self._resolve_common_term_cfg(term_name, term_cfg, min_argc=2)
            # add function to list
            self._term_names.append(term_name)
            self._term_cfgs.append(term_cfg)
            # check if the term is a class
            if isinstance(term_cfg.func, ManagerTermBase):
                self._class_term_cfgs.append(term_cfg)
