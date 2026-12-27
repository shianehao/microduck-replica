"""HD1910 walking task with the servo spread measured on our own bench.

Same geometry, actions, observations, rewards and curriculum as
``microduck_hd1910_env_cfg``; only the actuator, its randomization and the mass
randomization differ. The bench stepped fifteen servos with a free horn and
fitted them with the same Luwu M6 json, so every number below is relative to it.
"""

import math
from copy import deepcopy
from dataclasses import replace
from functools import partial

import mujoco
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.actuator.feetech_joint_dr_bam import FeetechJointDRBamActuatorCfg
from . import mdp as microduck_mdp
from .microduck_hd1910_env_cfg import (
    HD1910_M6_JSON,
    MicroduckHD1910RlCfg,
    make_microduck_hd1910_velocity_env_cfg,
)

# --- Gain ---------------------------------------------------------------------
# Position P register the runtime writes (robotd gain 200 -> 7, 142 -> 5); D is 0.
SERVO_P = 7
GAIN_TYPICAL = 0.71  # MEASURED: duty per radian over the json's at the same P, typical servo
GAIN_LOWEST = 0.62  # MEASURED: lowest ever fitted, before break-in (0.67 after it)
GAIN_HIGHEST = 0.78  # MEASURED: highest of the fifteen servos
KP_FW = SERVO_P * GAIN_TYPICAL
KP_SCALE_RANGE = (GAIN_LOWEST / GAIN_TYPICAL, GAIN_HIGHEST / GAIN_TYPICAL)

# --- Friction, as a scale on the json's own terms -------------------------------
NO_LOAD_FRICTION_NM = (0.32e-3, 2.82e-3)  # MEASURED: static friction, free horn, after break-in
JSON_NO_LOAD_FRICTION_NM = 25.4e-3  # the json's friction_base + friction_stribeck
# Low end MEASURED (0.32 / 25.4 = 0.013, rounded down); high end ASSUMED: a margin
# over the measured 2.82 / 25.4 = 0.11. Sampled log-uniformly, see mdp.
NO_LOAD_FRICTION_SCALE_RANGE = (0.01, 0.5)
LOAD_FRICTION_SCALE_RANGE = (0.5, 1.1)  # ASSUMED: friction under load was not measured

# --- Supply ---------------------------------------------------------------------
VIN_RANGE = (7.0, 8.4)  # MEASURED: 2S pack, from discharged to full, unloaded
VIN_MIN = 6.4  # MEASURED: lowest supply seen, twelve servos moving on thin wire
# ASSUMED: V of sag per N·m of summed |motor torque|. That bench sagged from 7.56 to
# 6.39 V at about 12 x 0.28 A, so 0.35 ohm; over kt (0.624) it is 0.56 V/N·m. The
# robot's wiring should be better, so this is the upper end.
VIN_DROP_GAIN_RANGE = (0.0, 0.55)

# --- Delay, in physics steps of 5 ms ----------------------------------------------
# MEASURED parts: reading age at use p50 8.7 / p95 13.3 ms, command to motion 6-11 ms.
# ASSUMED: lumping both into the command delay, and the 5-30 ms envelope around them.
DELAY_LAG_RANGE = (1, 6)

# --- Mass -------------------------------------------------------------------------
BODY_MASS_KG: float | None = None  # not weighed yet; whole robot with battery, in kg
MASS_SCALE_RANGE_WEIGHED = (0.95, 1.05)  # ASSUMED: around BODY_MASS_KG once it is set
# ASSUMED: around the MJCF's 0.737 kg while not weighed; covers a 0.820 kg HD-1910 build.
MASS_SCALE_RANGE_UNWEIGHED = (0.95, 1.15)


def _spec_with_total_mass(base_spec_fn, mass_kg: float) -> mujoco.MjSpec:
    """A fresh spec with every body's mass and inertia scaled to total ``mass_kg``."""
    spec = base_spec_fn()
    bodies = [body for body in spec.bodies if body.name != "world"]
    if not all(body.explicitinertial for body in bodies):
        raise ValueError("Mass scaling needs an explicit <inertial> on every body")
    ratio = mass_kg / sum(body.mass for body in bodies)
    for body in bodies:
        body.mass *= ratio
        body.inertia = body.inertia * ratio
        body.fullinertia = body.fullinertia * ratio
    return spec


def make_microduck_hd1910_bench_velocity_env_cfg(
    play: bool = False,
    rough: bool = False,
    body_mass_kg: float | None = BODY_MASS_KG,
) -> ManagerBasedRlEnvCfg:
    if body_mass_kg is not None and not (math.isfinite(body_mass_kg) and body_mass_kg > 0):
        raise ValueError(f"body_mass_kg must be a positive number, got {body_mass_kg}")
    cfg = make_microduck_hd1910_velocity_env_cfg(play=play, rough=rough)

    # The parent factory already returns its own copy of the robot.
    robot = cfg.scene.entities["robot"]
    robot.articulation.actuators = (
        FeetechJointDRBamActuatorCfg(
            json_path=str(HD1910_M6_JSON),
            target_names_expr=(r"^(?!passive_).*",),
            kp_fw=KP_FW,
            vin_range=VIN_RANGE,
            vin_drop_gain_range=VIN_DROP_GAIN_RANGE,
            vin_min=VIN_MIN,
            delay_min_lag=DELAY_LAG_RANGE[0],
            delay_max_lag=DELAY_LAG_RANGE[1],
        ),
    )

    # Replaces the parent's one-scalar-per-env friction event.
    cfg.events.pop("randomize_joint_friction")
    cfg.events["randomize_servo_spread"] = EventTermCfg(
        func=microduck_mdp.randomize_bam_joint_scales,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "kp_range": KP_SCALE_RANGE,
            "no_load_friction_range": NO_LOAD_FRICTION_SCALE_RANGE,
            "load_friction_range": LOAD_FRICTION_SCALE_RANGE,
        },
    )

    # The parent's event scales trunk_base only, 27 % of the mass: +15 % there is
    # +4 % on the robot. What is unknown here is the whole robot's mass.
    if body_mass_kg is not None:
        robot.spec_fn = partial(_spec_with_total_mass, robot.spec_fn, body_mass_kg)
    cfg.events["randomize_mass_inertia"] = EventTermCfg(
        func=microduck_mdp.randomize_total_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "scale_range": (
                MASS_SCALE_RANGE_UNWEIGHED
                if body_mass_kg is None
                else MASS_SCALE_RANGE_WEIGHED
            ),
        },
    )
    return cfg


MicroduckHD1910BenchRlCfg = replace(
    deepcopy(MicroduckHD1910RlCfg),
    experiment_name="microduck_hd1910_bench_velocity",
    run_name="hd1910_bench",
    logger="tensorboard",
)
