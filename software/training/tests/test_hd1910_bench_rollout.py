"""Step the bench task for real: on CUDA when there is one, else on the CPU (slow)."""

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.tasks import microduck_hd1910_bench_env_cfg as bench


def test_bench_rollout_mass_and_partial_reset():
    cfg = load_env_cfg("Mjlab-Velocity-Flat-MicroDuck-HD1910-Bench")
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg, device="cuda:0" if torch.cuda.is_available() else "cpu")
    try:
        obs, _ = env.reset(seed=7)
        assert obs["actor"].shape == (4, 61)
        assert env.action_manager.total_action_dim == 14
        robot = env.scene["robot"]
        (actuator,) = robot.actuators
        assert actuator.kp_scale.shape == (4, 14)

        # One mass factor per env, shared by all its bodies.
        body_ids = robot.indexing.body_ids
        default = env.sim.get_default_field("body_mass")[body_ids]
        factor = env.sim.model.body_mass[:, body_ids] / default
        torch.testing.assert_close(factor, factor[:, :1].expand_as(factor))
        assert factor[:, 0].unique().numel() == 4
        lo, hi = bench.MASS_SCALE_RANGE_UNWEIGHED
        assert factor.min() >= lo - 1e-5 and factor.max() <= hi + 1e-5

        for step in range(20):
            action = torch.zeros((4, 14), device=env.device)
            action[1, 0] = 0.1
            obs, reward, terminated, truncated, _ = env.step(action)
            assert not (terminated | truncated).any()
            assert torch.isfinite(obs["actor"]).all()
            assert torch.isfinite(reward).all()
            assert torch.isfinite(robot.data.joint_pos).all()
            if step == 9:
                before = actuator.kp_scale.clone()
                env.reset(env_ids=torch.tensor([0], device=env.device))
                assert (actuator.kp_scale[0] != before[0]).any()
                assert torch.equal(actuator.kp_scale[1:], before[1:])
        friction = env.sim.model.dof_frictionloss[:, actuator._dof_ids]
        assert (friction > 0).all()
        assert (friction.std(dim=1) > 0).all()
    finally:
        env.close()
