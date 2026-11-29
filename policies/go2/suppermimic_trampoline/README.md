# Go2 SuperMimic (`TO+Mimic`) — 蹦床 9 技能统一部署包（`b4_9skills_hip48`）

本目录包含当前唯一现役的 `TO+Mimic` Go2 蹦床 9 技能（1 站立 + 4 单圈空翻 + 4 双圈空翻 + 1 垂直跳高）C++ `unitree_mujoco` + ROS2 `legged_rl_deploy_node` 部署包。早期未接入 `85 A` 母线断电保护的 `stock / pump / boost / b1_double` 历史导出包已清理（如需历史复现，源检查点仍保存在 `/home/rkz/code/supermimic_ws/supermimic-go2-flip/logs/`，Git 历史提交见 `c09ee70`）。

> **安全声明**：`sim2sim` 闭环评测属于诊断工具，不等同于真机安全证明。上实物前须先完成 12 关节真实机械硬限位与编码器零偏实测，并按“站立 → 4 单翻 → `left2/right2`”分级推进（完整实测数据与分级建议见 `unitree_rl_mjlab-trampoline/doc/experiments/tomimic_b4_9skills_hip48_rkz5090_20261129/README.md`）。

## 模型与配置清单（Provenance）

- **训练仓库与提交**：`/home/rkz/code/supermimic_ws/supermimic-go2-flip`（`feat/go2-trampoline-flip @ 210f5a0`）
- **源检查点**：`logs/go2_trampoline_b4_9skills_hip48_margin075_resume3000/best/go2_suppermimic.onnx`（`step 1250`）
- **部署 YAML**：`multi-policies-b4-9skills-hip48.yaml`
- **部署 ONNX**：`models/go2_trampoline_b4_9skills_hip48.onnx`（`[1, 240]` 本体观测 + `clip_id / step_idx`）
  - SHA-256：`8c1f3060841731b515b687353d7ee5fc6c67fcd0197cba718de723613ce8ef71`
- **动作清单与轨迹**：`manifest_b4_9skills_hip48.json`、`motions/50_b4_stand_hold.npz` .. `59_b4_jump1.npz`
- **对齐物理与控制参数**：
  - 策略 PD 增益（`ppo01_65`）：髋/大腿 `17.6918 / 1.1263`，小腿 `65.2191 / 4.1520`，`action_scale = 0.5`，与底层 `FixStand` 解耦；
  - 电机与电源：`4Q GO-M8010-6` + `I_fit` + `R_batt = 0.036 Ω` 动态压降 + `85 A` 放电与 Scheme A 过压/回充硬切断，`enable_torque_clip: false`；
  - 机械限位：髋外展/内收按规格书收紧至 `±48°`（`±0.83776 rad`，待真机实测复核）；
  - 蹦床训练范围：`L1 l1_t72_r193`（`k_s ∈ [650, 2700] N/m`, `admission_e_box = (0.50, 0.90)`，四足 `timeconst = 0.01 s`），已通过 `L1 {32.25, 30.5, 28.8} V` 与未见 `L2 61/73` 节点钢索床 50 回合真实 C++ 闭环 `sim2sim`（50/50 零跌倒零断电，47/50 零越限）。

## 手动可视化启动（双终端 + 手柄）

**终端 1：C++ `unitree_mujoco`（支持 `--bed l1` / `l2_61` / `l2_r3` 与 `--motor-bus-voltage 32.25 / 30.5 / 28.8`）**

```bash
cd /home/rkz/code/unitree_ws
source src/unitree_lowlevel/scripts/setup.sh lo jazzy
ros2 run unitree_mujoco unitree_mujoco \
  --config src/unitree_mujoco/simulate/config/go2.yaml \
  --bed l1 \
  --motor-bus-voltage 32.25 \
  --motor-battery-internal-resistance 0.036
```

**终端 2：ROS2 `legged_rl_deploy_node`**

```bash
cd /home/rkz/code/unitree_ws
./src/legged_rl_deploy/scripts/run.sh lo jazzy \
  ros2 run legged_rl_deploy legged_rl_deploy_node lo \
  src/legged_rl_deploy/policies/go2/suppermimic_trampoline/multi-policies-b4-9skills-hip48.yaml
```

## 手柄操作顺序与按键映射

1. `L2 + A`：进入低层 `FixStand`（在网面上等网面振停稳）。
2. `START`：切入默认 `stand` 策略（`50_b4_stand_hold`）。
3. 在 `stand` 下按对应组合键触发动作；落地稳站后按 `START` 返回 `stand`，随时按 `SELECT` 返回 `FixStand`、`L2 + B` 急停卸力。

| 配置名 | 技能 | `clip_id` | 手柄触发键 |
|---|---|---|---|
| `50_b4_stand_hold` | 站立保持 | `0` | 默认 / `START` |
| `51_b4_front1` | 单圈前空翻 | `1` | `up` |
| `52_b4_back1` | 单圈后空翻 | `2` | `down` |
| `53_b4_left1` | 单圈左滚翻 | `3` | `left` |
| `54_b4_right1` | 单圈右滚翻 | `4` | `right` |
| `55_b4_front2` | 双圈前空翻 | `5` | `R1 + up` |
| `56_b4_back2` | 双圈后空翻 | `6` | `R1 + down` |
| `57_b4_left2` | 双圈左滚翻 | `7` | `R1 + left` |
| `58_b4_right2` | 双圈右滚翻 | `8` | `R1 + right` |
| `59_b4_jump1` | 垂直跳高 | `9` | `L1 + up` |

## 自动化 C++ 闭环评测

`eval/eval_suppermimic_trampoline_sim2sim.py` 提供 `score_trampoline_flip_trace` 等方案 1 评分与 ROS2 闭环辅助工具；当前 `b4_9skills_hip48` 50 回合全套评测入口位于：
`/home/rkz/code/unitree_rl_mjlab-trampoline/doc/experiments/tomimic_b4_9skills_hip48_rkz5090_20261129/run_b4_9skills_cpp_sim2sim.py`。
