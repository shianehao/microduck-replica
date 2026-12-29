"""The HD1910 bench task: measured ranges, split friction, per-joint sampling."""

import inspect
import json
import re
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
from mjlab.utils.os import dump_yaml

from mjlab_microduck.actuator.feetech_bam import FeetechBamActuator, FeetechBamActuatorCfg
from mjlab_microduck.actuator.feetech_joint_dr_bam import FeetechJointDRBamActuatorCfg
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks import microduck_hd1910_bench_env_cfg as bench
from mjlab_microduck.tasks.microduck_hd1910_env_cfg import (
    HD1910_M6_JSON,
    make_microduck_hd1910_velocity_env_cfg,
)
from mjlab_microduck.tasks.microduck_velocity_env_cfg import make_microduck_velocity_env_cfg

FLAT = "Mjlab-Velocity-Flat-MicroDuck-HD1910-Bench"
ROUGH = "Mjlab-Velocity-Rough-MicroDuck-HD1910-Bench"
NUM_JOINTS = 14


def _actuator_cfg(cfg):
    (actuator,) = cfg.scene.entities["robot"].articulation.actuators
    return actuator


def _bench_actuator(num_envs=5):
    names = [f"j{i}" for i in range(NUM_JOINTS)]
    actuator = _actuator_cfg(load_env_cfg(FLAT)).build(None, list(range(NUM_JOINTS)), names)
    actuator._init_joint_scales(num_envs, "cpu")
    return actuator


def _torques(num_envs=5):
    generator = torch.Generator().manual_seed(0)
    motor, external = torch.randn(2, num_envs, NUM_JOINTS, generator=generator)
    return motor, external, torch.rand(num_envs, NUM_JOINTS, generator=generator)


def _randomize(actuator, env_ids):
    env = SimpleNamespace(
        num_envs=actuator.kp_scale.shape[0],
        device="cpu",
        scene={"robot": SimpleNamespace(actuators=[actuator])},
    )
    params = load_env_cfg(FLAT).events["randomize_servo_spread"].params
    mdp.randomize_bam_joint_scales(env, env_ids, **params)


def _scales(actuator):
    return {
        "kp": actuator.kp_scale.clone(),
        "no_load": actuator.no_load_friction_scale.clone(),
        "load": actuator.load_friction_scale.clone(),
    }


@pytest.mark.parametrize("task", [FLAT, ROUGH])
def test_registered_with_own_experiment(task):
    assert task in list_tasks()
    rl = load_rl_cfg(task)
    assert rl.experiment_name == "microduck_hd1910_bench_velocity"
    assert rl.logger == "tensorboard"
    assert rl.actor.obs_normalization
    assert load_rl_cfg(task.removesuffix("-Bench")).experiment_name == "microduck_hd1910_velocity"


@pytest.mark.parametrize("task", [FLAT, ROUGH])
@pytest.mark.parametrize("play", [False, True])
def test_everything_but_actuator_and_dr_is_the_parents(task, play):
    cfg = load_env_cfg(task, play=play)
    parent = load_env_cfg(task.removesuffix("-Bench"), play=play)
    assert list(cfg.observations["actor"].terms) == list(parent.observations["actor"].terms)
    for name in ("observations", "actions", "rewards", "commands", "curriculum", "terminations"):
        assert repr(getattr(cfg, name)) == repr(getattr(parent, name)), name
    assert cfg.decimation == parent.decimation
    assert cfg.sim.mujoco.timestep == parent.sim.mujoco.timestep

    robot, parent_robot = cfg.scene.entities["robot"], parent.scene.entities["robot"]
    assert robot.spec_fn is parent_robot.spec_fn  # BODY_MASS_KG is None
    assert robot.init_state == parent_robot.init_state

    replaced = {"randomize_joint_friction", "randomize_servo_spread", "randomize_mass_inertia"}
    assert set(cfg.events) ^ set(parent.events) == replaced - {"randomize_mass_inertia"}
    for name in set(parent.events) - replaced:
        assert repr(cfg.events[name]) == repr(parent.events[name]), name


def test_bench_factory_leaves_other_tasks_alone():
    def others():
        cfgs = (make_microduck_hd1910_velocity_env_cfg(), make_microduck_velocity_env_cfg())
        return [re.sub(r" at 0x[0-9a-f]+", "", repr(cfg)) for cfg in cfgs]

    before = others()
    cfg = bench.make_microduck_hd1910_bench_velocity_env_cfg(body_mass_kg=0.82)
    cfg.scene.entities["robot"].init_state.joint_pos[".*left_hip_pitch.*"] = 1.0
    assert others() == before

    hd1910 = make_microduck_hd1910_velocity_env_cfg()
    actuator = _actuator_cfg(hd1910)
    assert type(actuator) is FeetechBamActuatorCfg
    assert (actuator.kp_fw, actuator.vin_range, actuator.vin_min) == (5.0, (7.4, 8.0), 7.0)
    assert (actuator.delay_min_lag, actuator.delay_max_lag) == (3, 6)
    assert "randomize_joint_friction" in hd1910.events
    assert _actuator_cfg(make_microduck_velocity_env_cfg()).motor_name == "xl330"


def test_actuator_ranges():
    cfg = load_env_cfg(FLAT)
    actuator = _actuator_cfg(cfg)
    assert type(actuator) is FeetechJointDRBamActuatorCfg
    assert actuator.json_path == str(HD1910_M6_JSON)
    assert actuator.kp_fw == pytest.approx(4.97)
    assert actuator.vin_range == (7.0, 8.4)
    assert actuator.vin_min == 6.4
    assert actuator.vin_drop_gain_range == (0.0, 0.55)
    step_ms = cfg.sim.mujoco.timestep * 1e3
    lags = (actuator.delay_min_lag, actuator.delay_max_lag)
    assert [lag * step_ms for lag in lags] == pytest.approx([5.0, 30.0])

    params = cfg.events["randomize_servo_spread"].params
    assert params["kp_range"] == pytest.approx((0.873, 1.099), abs=1e-3)
    # In register units this is the measured band whatever P is written.
    assert [actuator.kp_fw * s / bench.SERVO_P for s in params["kp_range"]] == pytest.approx([0.62, 0.78])
    assert params["no_load_friction_range"] == (0.01, 0.5)
    assert params["load_friction_range"] == (0.5, 1.1)
    assert cfg.events["randomize_mass_inertia"].params["scale_range"] == (0.95, 1.15)


def test_no_load_budget_spans_the_measured_friction():
    params = json.loads(HD1910_M6_JSON.read_text())
    static = params["friction_base"] + params["friction_stribeck"]
    assert static == pytest.approx(bench.JSON_NO_LOAD_FRICTION_NM, abs=5e-5)

    actuator = _bench_actuator()
    zero, at_rest = torch.zeros(5, NUM_JOINTS), torch.ones(5, NUM_JOINTS)
    budgets = []
    for scale in bench.NO_LOAD_FRICTION_SCALE_RANGE:
        actuator.no_load_friction_scale.fill_(scale)
        actuator.load_friction_scale.fill_(123.0)  # must not matter without torque
        budget = actuator._compute_friction_budget(zero, zero, at_rest)
        torch.testing.assert_close(budget, torch.full_like(budget, static * scale))
        budgets.append(budget.max().item())
    assert budgets[0] <= bench.NO_LOAD_FRICTION_NM[0]
    assert budgets[1] >= bench.NO_LOAD_FRICTION_NM[1]


def test_friction_split_and_parent_equivalence():
    actuator = _bench_actuator()
    motor, external, stribeck = _torques()
    parent = FeetechBamActuator._compute_friction_budget(actuator, motor, external, stribeck)
    torch.testing.assert_close(
        actuator._compute_friction_budget(motor, external, stribeck), parent)

    model = actuator._bam_model
    no_load = model.friction_base.value + stribeck * model.friction_stribeck.value
    generator = torch.Generator().manual_seed(1)
    a, b = torch.rand(2, 5, NUM_JOINTS, generator=generator)
    actuator.no_load_friction_scale, actuator.load_friction_scale = a, b
    torch.testing.assert_close(
        actuator._compute_friction_budget(motor, external, stribeck),
        no_load * a + (parent - no_load) * b)

    # The inherited per-env scale still multiplies the whole budget.
    split = actuator._compute_friction_budget(motor, external, stribeck)
    actuator.friction_scale = torch.full((5, 1), 0.5)
    torch.testing.assert_close(
        actuator._compute_friction_budget(motor, external, stribeck), split * 0.5)


def test_sampling_is_per_joint_in_range_and_does_not_accumulate():
    torch.manual_seed(0)
    actuator = _bench_actuator(num_envs=2000)
    for _ in range(50):
        _randomize(actuator, None)
    bounds = {
        "kp": bench.KP_SCALE_RANGE,
        "no_load": bench.NO_LOAD_FRICTION_SCALE_RANGE,
        "load": bench.LOAD_FRICTION_SCALE_RANGE,
    }
    for name, value in _scales(actuator).items():
        lo, hi = bounds[name]
        assert value.shape == (2000, NUM_JOINTS)
        assert value.min() >= lo * (1 - 1e-5) and value.max() <= hi * (1 + 1e-5), name
        # Still filling the range after 50 resets, and independent between joints.
        assert value.min() < lo * 1.05 and value.max() > hi * 0.95, name
        assert (value.std(dim=1) > 0).all(), name
        correlation = torch.corrcoef(value.T) - torch.eye(NUM_JOINTS)
        assert correlation.abs().max() < 0.15, name


def test_partial_reset_touches_only_those_envs():
    torch.manual_seed(0)
    actuator = _bench_actuator()
    _randomize(actuator, None)
    before = _scales(actuator)
    _randomize(actuator, torch.tensor([1, 3]))
    for name, value in _scales(actuator).items():
        torch.testing.assert_close(value[[0, 2, 4]], before[name][[0, 2, 4]], rtol=0, atol=0)
        assert (value[[1, 3]] != before[name][[1, 3]]).any(dim=1).all(), name


def test_weighed_mass_scales_every_body_of_its_own_spec(tmp_path):
    assert inspect.signature(
        bench.make_microduck_hd1910_bench_velocity_env_cfg
    ).parameters["body_mass_kg"].default is bench.BODY_MASS_KG
    base = load_env_cfg(FLAT).scene.entities["robot"].spec_fn().compile()
    cfg = bench.make_microduck_hd1910_bench_velocity_env_cfg(body_mass_kg=0.82)
    robot = cfg.scene.entities["robot"]
    for _ in range(2):  # a second build must not scale twice
        model = robot.spec_fn().compile()
    ratio = 0.82 / base.body_mass.sum()
    assert model.body_mass.sum() == pytest.approx(0.82)
    np.testing.assert_allclose(model.body_mass, base.body_mass * ratio)
    np.testing.assert_allclose(model.body_inertia, base.body_inertia * ratio, rtol=1e-6)
    np.testing.assert_allclose(model.body_ipos, base.body_ipos)
    assert cfg.events["randomize_mass_inertia"].params["scale_range"] == (0.95, 1.05)
    # The shared spec still has the MJCF's mass, and train.py can dump this cfg.
    shared = load_env_cfg("Mjlab-Velocity-Flat-MicroDuck-HD1910").scene.entities["robot"]
    assert shared.spec_fn().compile().body_mass.sum() == base.body_mass.sum()
    dump_yaml(tmp_path / "env.yaml", asdict(cfg))


@pytest.mark.parametrize("mass", [0.0, -1.0, float("nan")])
def test_bad_mass_is_refused(mass):
    with pytest.raises(ValueError):
        bench.make_microduck_hd1910_bench_velocity_env_cfg(body_mass_kg=mass)
