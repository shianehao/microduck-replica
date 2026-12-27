"""Feetech BAM actuator with per-joint gain and split friction scales.

``FeetechBamActuator`` carries one gain scale and one friction scale per env. On
the bench the spread is between servos, and only the friction at no load was
measured, so this subclass

- widens ``kp_scale`` from (N, 1) to (N, J). ``BamActuator.compute`` multiplies it
  into ``act.kp``, which then only meets (N, J) tensors, so nothing else changes;
- scales the no-load part of the friction budget (Coulomb + its Stribeck term) and
  the load-dependent part (every ``load_friction_*`` term) separately, per joint.

The inherited per-env ``friction_scale`` still multiplies both parts. Viscous
friction is not part of this budget and stays at the json's value.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .feetech_bam import FeetechBamActuator, FeetechBamActuatorCfg


class FeetechJointDRBamActuator(FeetechBamActuator):
    def initialize(self, mj_model, model, data, device) -> None:
        super().initialize(mj_model, model, data, device)
        self._init_joint_scales(data.nworld, device)

    def _init_joint_scales(self, num_envs: int, device) -> None:
        ones = torch.ones(num_envs, len(self._target_names), device=device)
        self.kp_scale = ones.clone()
        self.default_kp_scale = ones.clone()
        self.no_load_friction_scale = ones.clone()
        self.load_friction_scale = ones.clone()

    def set_joint_scales(
        self,
        env_ids: torch.Tensor,
        kp: torch.Tensor,
        no_load_friction: torch.Tensor,
        load_friction: torch.Tensor,
    ) -> None:
        """Overwrite the scales of ``env_ids``; each argument is (len(env_ids), J)."""
        self.set_gains(env_ids, kp_scale=kp)
        self.no_load_friction_scale[env_ids] = no_load_friction
        self.load_friction_scale[env_ids] = load_friction

    def _compute_friction_budget(
        self,
        motor_torque: torch.Tensor,
        external_torque: torch.Tensor,
        stribeck_coeff: torch.Tensor,
    ) -> torch.Tensor:
        total = super()._compute_friction_budget(
            motor_torque, external_torque, stribeck_coeff
        )
        # Every load term of BAM m3-m6 vanishes at zero torque, so the same
        # function evaluated there is the no-load part.
        zero = torch.zeros_like(motor_torque)
        no_load = super()._compute_friction_budget(zero, zero, stribeck_coeff)
        return (
            no_load * self.no_load_friction_scale
            + (total - no_load) * self.load_friction_scale
        )


@dataclass(kw_only=True)
class FeetechJointDRBamActuatorCfg(FeetechBamActuatorCfg):
    def build(self, entity, target_ids, target_names) -> FeetechJointDRBamActuator:
        return FeetechJointDRBamActuator(self, entity, target_ids, target_names)
