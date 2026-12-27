# HD1910 台架实测版行走任务

与 [HD1910 基线](hd1910-baseline.md) 相同的几何、动作、观测、奖励和课程，只更换
执行器随机化和质量随机化。基线任务保持不变。

| 入口 | 用途 |
|---|---|
| `Mjlab-Velocity-Flat-MicroDuck-HD1910-Bench` | 平地 |
| `Mjlab-Velocity-Rough-MicroDuck-HD1910-Bench` | 地形 |

日志目录为 `logs/rsl_rl/microduck_hd1910_bench_velocity/`，默认 TensorBoard。

## 数据来源

十五颗飞特 HD-1910，空载舵盘阶跃响应，用同一份 LuwuDynamics M6 参数拟合。
记录在 `shianehao/microduck` 的
`coproc-firmware/bench/2026-12-07-sweep12-retest/rank-pooled.txt`。
第十五颗（嘴部）不在仿真的 14 个关节里。

## 随机化范围

所有数字都是 `tasks/microduck_hd1910_bench_env_cfg.py` 顶部的常量。

| 项目 | 取值 | 采样 | 依据 |
|---|---|---|---|
| 标称增益 `kp_fw` | 7 × 0.71 = 4.97 | 固定 | 实测 MEASURED |
| 增益倍率 | 0.873–1.099（即 0.62–0.78 ÷ 0.71） | 每回合、每关节 | 实测 MEASURED |
| 空载摩擦倍率 | 0.01–0.5，对数均匀 | 每回合、每关节 | 下限实测（0.32 mN·m）；实测上限是 0.11（2.82 mN·m），到 0.5 是余量 ASSUMED |
| 负载摩擦倍率 | 0.5–1.1 | 每回合、每关节 | 未测量 ASSUMED |
| 电源电压 | 7.0–8.4 V | 每环境，启动时 | 电池范围 MEASURED |
| 电压下限 `vin_min` | 6.4 V | 固定 | 实测最低值 MEASURED |
| 压降系数 | 0–0.55 V/N·m | 每环境，启动时 | 由台架压降推算 ASSUMED |
| 指令延迟 | 1–6 个仿真步，即 5–30 ms | 每仿真步、每环境 | 读数年龄与指令到动作时间为实测；合并为指令延迟是 ASSUMED |
| 整机质量与惯量 | 0.95–1.15（未称重）；±5%（已称重） | 每环境一个系数，启动时 | ASSUMED |

- 参数文件自带的空载静摩擦是 25.4 mN·m，实测只有它的 1.3%–11%，所以空载部分和
  负载部分分开缩放。
- 0.71 与负载摩擦 0.5–1.1 不完全自洽：台架拟合时所有摩擦项（含负载项）共用一个系数，
  0.71 是在负载摩擦约为原参数 1%–11% 时拟合出来的。若实际负载摩擦更高，0.71 可能偏低。
  需要带负载的台架测试才能确定。
- 压降系数乘的是所有关节电机力矩绝对值之和。台架上十二颗舵机约 3.4 A 时从
  7.56 V 降到 6.39 V，约 0.35 Ω，除以 `kt` 得 0.56 V/N·m。那是细线，所以作为上限。
- 基线的质量随机化只作用于躯干（占 27%），躯干 +15% 只相当于整机 +4%，覆盖不了
  820 g 的同类整机。本任务对所有刚体使用同一个系数。

## 怎么运行

```bash
# 短训练，检查链路
uv run --frozen train Mjlab-Velocity-Flat-MicroDuck-HD1910-Bench \
  --env.scene.num-envs 64 --agent.max-iterations 5

# 没有 GPU 时加 --gpu-ids None，只适合检查链路
uv run --frozen train Mjlab-Velocity-Flat-MicroDuck-HD1910-Bench \
  --gpu-ids None --env.scene.num-envs 16 --agent.max-iterations 2

# 正式训练（4 GB 显存先从 --env.scene.num-envs 1024 试起）
uv run --frozen train Mjlab-Velocity-Flat-MicroDuck-HD1910-Bench \
  --env.scene.num-envs 4096

# 测试（没有 CUDA 时步进测试在 CPU 上运行，首次需编译一分多钟）
uv run --frozen --with pytest python -m pytest -q \
  tests/test_hd1910_bench_cfg.py tests/test_hd1910_bench_rollout.py
```

## 修改 P

改 `SERVO_P` 一个数。它是写入舵机的 P 寄存器值，对应 robotd 的 `gain`：200 → 7，
142 → 5。倍率范围是相对值，不用改。P=5 时标称 `kp_fw` 为 3.55，关节明显更软，
零动作站姿检查（见下）中 32 个环境倒下 23 个，策略必须主动保持平衡。实机的 `gain` 必须与训练时一致，D 为 0。

## 修改质量

整机（含电池）称重后，把 `BODY_MASS_KG = None` 改成以千克为单位的数字，例如 `0.82`。
所有刚体的质量和惯量按比例缩放到该总质量，随机化自动变为 ±5%。质心位置和质量分布
仍是 MJCF 的，不会随之校正。

## 站姿检查

CPU，32 个环境，零动作，无推力，不自动重置，3 秒：基线 32 个全部站住，最大倾角
7.0°；本任务 31 个站住，最大倾角 14.0°，1 个倒下。实测摩擦更低、范围更宽，默认
站姿靠自身保持的余量变小。这里没有训练出的策略，也没有实机验证。
