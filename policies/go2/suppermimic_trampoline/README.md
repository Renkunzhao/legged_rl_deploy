# Go2 SuperMimic + BlinkMimic — 名义预紧力 L1 蹦床多方向单/双圈与借弹跳空翻部署包

本目录将训练于 `/home/rkz/code/supermimic_ws/supermimic-go2-flip`（分支 `feat/go2-trampoline-flip`）的名义预紧力 L1 蹦床空翻策略完整接入 C++ `unitree_mujoco`（2 ms、PGS、`implicitfast`、`4Q GO-M8010-6` 电机曲线）与 `legged_rl_deploy_node`。

> [!CAUTION]
> **真机安全阻断提示（2026-11-27 审计）**：本目录下当前已导出的 `stock / pump / b1_double` 权重训练时尚未接入宇树确认的 **`85 A` 直流母线过流硬切断保护**（C++ 闭环 `sim2sim` 诊断实测起蹬峰值母线电流达 **`94–190 A`**，在默认 `go2.yaml` `85 A trip` 下会触发整机断电锁存）。**严禁将当前权重直接用于真机实验**；仅保留作无母线限流历史仿真对照基线，待基于 `80 A` 软惩罚 / `85 A` 切断重训的新版策略验证后替换。

> **重要物理与安全边界**：
> 1. 名义 L1 蹦床模型参数来自 `[蹦床模型]` 暂定推荐（尚未完成真床实测标定，亦未启用床参数 DR；其中 `1450/100/1.0/20` 等名义床参数为 `建议值，未经用户确认`，而四足接触时间常数 `0.01 s` 已于 `2026-11-26` 经用户确认统一）：`n_pins=72`、`rim_radius=1.93 m`、`anchor_radius=2.10 m`、`flex_radius=0.03 m`、`k_s=1450 N/m`、`T0=100 N`、`m_eff=1.0 kg`、`c_z=20 N·s/m`、足端接触 `priority=1, solref=(0.01, 1), solimp=(0.9, 0.99, 0.001, 0.5, 2)`。
> 2. **严格 28.8 V 实机包络**（`multi-policies.yaml`、`multi-policies-pump.yaml`、`multi-policies-28p8v-full.yaml`）：受限于原厂 GO-M8010-6 四象限电机包络，单圈四向/双圈左右滚翻使用原位单跳（`stock_25`，`step=3250`），而双圈正/反空翻采用 **1~2 次直立垫跳储能再起翻的借弹跳策略（`pump_stock`, `B=2/B=3`, `step=3250`）**。
> 3. **2.0x 放宽电机包络**（`multi-policies-boost.yaml`）：原位单跳双圈正/反空翻（`boost_9`，默认导出在 `0..4 ms` 总线延迟 DR 下继续收敛的终步检查点 `step=3999` `logs/go2_trampoline_boost_9/go2_suppermimic.onnx`，保留 `best/ step=2000` 仅作历史对照），**仅供仿真研究（须搭配 `eval_go2.yaml --boost`），严禁直接用于原厂硬件**。
> 4. ONNX 策略维持纯粹体载 `[1, 240]` 本体感知与指令输入（零地面/网面外部传感器），World Model 的显式 `43D` 床面状态仅在训练期使用。

## 模型来源与 SHA256 校验（Provenance）

- **训练工作树**：`/home/rkz/code/supermimic_ws/supermimic-go2-flip`（分支 `feat/go2-trampoline-flip`，基准 `4b3d58ecdd83623821e366c9f777128d79f59d57`）
- **详尽技术文档与实验报告**：
  - Agent 交接手册：`/home/rkz/code/supermimic_ws/supermimic-go2-flip/docs/TRAMPOLINE_SUPERMIMIC_AGENT_GUIDE_ZH.md`
  - 训练/评测完整报告：`/home/rkz/code/supermimic_ws/supermimic-go2-flip/docs/GO2_TRAMPOLINE_FLIP_REPORT_ZH.md`
- **Stock 28.8 V（25 条）**：`models/go2_trampoline_stock.onnx`
  - 源检查点：`/home/rkz/code/supermimic_ws/supermimic-go2-flip/logs/go2_trampoline_stock_25/best/go2_suppermimic.onnx`
  - SHA256：`295f090f0dc8f562ddf11cf176107112a9d76753db649b08fe9cfabd55c768a2`
- **Pump 28.8 V 借弹跳（6 条）**：`models/go2_trampoline_pump.onnx`
  - 源检查点：`/home/rkz/code/supermimic_ws/supermimic-go2-flip/logs/go2_trampoline_pump_stock/best/go2_suppermimic.onnx`
  - SHA256：`83e981b174cb17ebdd93e07867070c83e2ba8480011a5396ece3c7de1cc2d8ed`
- **Boost 2.0x 原位双圈（9 条）**：`models/go2_trampoline_boost.onnx`
  - 源检查点：`/home/rkz/code/supermimic_ws/supermimic-go2-flip/logs/go2_trampoline_boost_9/go2_suppermimic.onnx`
  - SHA256：`17a218f9d957b442fa2a335943a8da170daff5ca457caaedabd96e176bbd3f27`

## 手动可视化启动（双终端 + 手柄）

先编译确保唯一蹦床场景与 `beds/` 床面 XML 及叠加配置安装就绪：

```bash
cd /home/rkz/code/unitree_ws
source /opt/ros/jazzy/setup.bash
colcon build --packages-select unitree_mujoco unitree_lowlevel legged_rl_deploy --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
source install/setup.bash
```

### A. 严格 28.8 V 电机（单控制器集成全部 29 个 28.8 V 技能，推荐：`multi-policies-28p8v-full.yaml`）

终端 1（统一使用 `eval_go2.yaml`：默认 `l2_r3` 73 节点 L2 网且 `boost: false`；这里通过 `--bed l1` 指定名义 L1 蹦床，也可替换为 `l2_43` / `l2_61` / `l2_r3` / `3x3` / `ground`）：

```bash
cd /home/rkz/code/unitree_ws
source src/unitree_lowlevel/scripts/setup.sh lo jazzy
ros2 run unitree_mujoco unitree_mujoco \
  --config "$PWD/src/unitree_mujoco/simulate/config/go2.yaml" \
  --eval "$PWD/src/unitree_mujoco/simulate/config/eval_go2.yaml" \
  --bed l1
```

终端 2（启动完整 28.8 V FSM；也可换为 `multi-policies.yaml`、`multi-policies-pump.yaml` 或 `multi-policies-b1-double.yaml`）：

```bash
cd /home/rkz/code/unitree_ws
./src/legged_rl_deploy/scripts/run.sh lo jazzy \
  ros2 run legged_rl_deploy legged_rl_deploy_node lo \
  src/legged_rl_deploy/policies/go2/suppermimic_trampoline/multi-policies-28p8v-full.yaml
```

### B. 放宽 2.0x 电机原位单跳双圈正/反空翻（仅仿真：`multi-policies-boost.yaml`）

终端 1（在 `eval_go2.yaml` 上追加 `--boost`，并按床型传 `--bed l1` / `l2_r3` / `l2_43` / `l2_61` / `3x3` / `ground`）：

```bash
cd /home/rkz/code/unitree_ws
source src/unitree_lowlevel/scripts/setup.sh lo jazzy
ros2 run unitree_mujoco unitree_mujoco \
  --config "$PWD/src/unitree_mujoco/simulate/config/go2.yaml" \
  --eval "$PWD/src/unitree_mujoco/simulate/config/eval_go2.yaml" \
  --bed l1 --boost
```

终端 2：

```bash
cd /home/rkz/code/unitree_ws
./src/legged_rl_deploy/scripts/run.sh lo jazzy \
  ros2 run legged_rl_deploy legged_rl_deploy_node lo \
  src/legged_rl_deploy/policies/go2/suppermimic_trampoline/multi-policies-boost.yaml
```

### 手柄操作顺序与按键映射

1. `L2 + A`：进入低层 `FixStand`（在 L1 网面上等待约 2.0 s 让网面振停稳）。
2. `START`：切入高层策略默认 `stand` 槽位（`00_stand_hold`）。
3. 在 `stand` 状态下按下方对应组合键执行空翻；落地恢复四足站稳后，按 `START` 返回 `stand` 即可触发下一动作；随时按 `SELECT` 回到 `FixStand`，`L2 + B` 急停。

#### Stock 28.8 V 技能（`multi-policies.yaml` / `multi-policies-28p8v-full.yaml`）
| 配置名 | 技能 | 圈数 | 触网次数 | 峰高参考 | `clip_id` | `multi-policies.yaml` 触发 | `28p8v-full` 触发 |
|---|---|---:|---:|---:|---:|---|---|
| `00_stand_hold` | `stand` | 0 | 0 | 0.262 m | `0` | `default (`START`)` | `default` |
| `01_single_front_z0550` | `single_front` | 1 | 1 | 0.549 m | `1` | `R1 + up` | `R1 + up` |
| `02_single_front_z0600` | `single_front` | 1 | 1 | 0.592 m | `2` | `up` | `up` |
| `03_single_front_z0650` | `single_front` | 1 | 1 | 0.649 m | `3` | `R2 + up` | `R2 + up` |
| `04_single_back_z0550` | `single_back` | 1 | 1 | 0.546 m | `4` | `R1 + down` | `R1 + down` |
| `05_single_back_z0600` | `single_back` | 1 | 1 | 0.596 m | `5` | `down` | `down` |
| `06_single_back_z0650` | `single_back` | 1 | 1 | 0.646 m | `6` | `R2 + down` | `R2 + down` |
| `07_single_roll_left_z0450` | `single_roll_left` | 1 | 1 | 0.461 m | `7` | `F1 + left` | `F1 + left` |
| `08_single_roll_left_z0500` | `single_roll_left` | 1 | 1 | 0.511 m | `8` | `R1 + left` | `R1 + left` |
| `09_single_roll_left_z0550` | `single_roll_left` | 1 | 1 | 0.559 m | `9` | `left` | `left` |
| `10_single_roll_left_z0600` | `single_roll_left` | 1 | 1 | 0.608 m | `10` | `R2 + left` | `R2 + left` |
| `11_single_roll_left_z0650` | `single_roll_left` | 1 | 1 | 0.657 m | `11` | `F2 + left` | `F2 + left` |
| `12_single_roll_right_z0450` | `single_roll_right` | 1 | 1 | 0.461 m | `12` | `F1 + right` | `F1 + right` |
| `13_single_roll_right_z0500` | `single_roll_right` | 1 | 1 | 0.511 m | `13` | `R1 + right` | `R1 + right` |
| `14_single_roll_right_z0550` | `single_roll_right` | 1 | 1 | 0.559 m | `14` | `right` | `right` |
| `15_single_roll_right_z0600` | `single_roll_right` | 1 | 1 | 0.608 m | `15` | `R2 + right` | `R2 + right` |
| `16_single_roll_right_z0650` | `single_roll_right` | 1 | 1 | 0.657 m | `16` | `F2 + right` | `F2 + right` |
| `17_double_roll_left_z0600` | `double_roll_left` | 2 | 1 | 0.603 m | `17` | `L1 + R1 + left` | `L1 + R1 + left` |
| `18_double_roll_left_z0650` | `double_roll_left` | 2 | 1 | 0.654 m | `18` | `L1 + F1 + left` | `L1 + F1 + left` |
| `19_double_roll_left_z0700` | `double_roll_left` | 2 | 1 | 0.704 m | `19` | `L1 + left` | `L1 + left` |
| `20_double_roll_left_z0750` | `double_roll_left` | 2 | 1 | 0.754 m | `20` | `L1 + R2 + left` | `L1 + R2 + left` |
| `21_double_roll_right_z0600` | `double_roll_right` | 2 | 1 | 0.603 m | `21` | `L1 + R1 + right` | `L1 + R1 + right` |
| `22_double_roll_right_z0650` | `double_roll_right` | 2 | 1 | 0.654 m | `22` | `L1 + F1 + right` | `L1 + F1 + right` |
| `23_double_roll_right_z0700` | `double_roll_right` | 2 | 1 | 0.705 m | `23` | `L1 + right` | `L1 + right` |
| `24_double_roll_right_z0750` | `double_roll_right` | 2 | 1 | 0.754 m | `24` | `L1 + R2 + right` | `L1 + R2 + right` |

#### Pump 28.8 V 借弹跳双圈前/后空翻（`multi-policies-pump.yaml` / `multi-policies-28p8v-full.yaml`）
| 配置名 | 技能 | 圈数 | 触网次数 | 峰高参考 | `clip_id` | `multi-policies-pump.yaml` 触发 | `28p8v-full` 触发 |
|---|---|---:|---:|---:|---:|---|---|
| `33_pump_double_front_b2_z0850` | `double_front` | 2 | 2 | 0.985 m | `1` | `R1 + up` | `L1 + R1 + up` |
| `34_pump_double_front_b3_z0950` | `double_front` | 2 | 3 | 1.185 m | `2` | `up` | `L1 + up` |
| `35_pump_double_back_b2_z0850` | `double_back` | 2 | 2 | 0.865 m | `3` | `R1 + down` | `L1 + R1 + down` |
| `36_pump_double_back_b2_z0900` | `double_back` | 2 | 2 | 0.917 m | `4` | `down` | `L1 + down` |
| `37_pump_double_back_b2_z0950` | `double_back` | 2 | 2 | 0.968 m | `5` | `R2 + down` | `L1 + R2 + down` |

#### Boost 2.0x 原位单跳双圈（`multi-policies-boost.yaml`）
| 配置名 | 技能 | 圈数 | 触网次数 | 峰高参考 | `clip_id` | `multi-policies-boost.yaml` 触发 |
|---|---|---:|---:|---:|---:|---|
| `25_double_front_z0850` | `double_front` | 2 | 1 | 0.867 m | `1` | `L1 + R1 + up` |
| `26_double_front_z0900` | `double_front` | 2 | 1 | 0.912 m | `2` | `R1 + up` |
| `27_double_front_z0950` | `double_front` | 2 | 1 | 0.965 m | `3` | `up` |
| `28_double_front_z1000` | `double_front` | 2 | 1 | 1.013 m | `4` | `R2 + up` |
| `29_double_back_z0950` | `double_back` | 2 | 1 | 0.965 m | `5` | `L1 + R1 + down` |
| `30_double_back_z1000` | `double_back` | 2 | 1 | 1.016 m | `6` | `R1 + down` |
| `31_double_back_z1050` | `double_back` | 2 | 1 | 1.067 m | `7` | `down` |
| `32_double_back_z1100` | `double_back` | 2 | 1 | 1.115 m | `8` | `R2 + down` |

## 自动化 C++ ROS 2 闭环验证与录制

```bash
cd /home/rkz/code/unitree_ws
/usr/bin/python3 src/legged_rl_deploy/policies/go2/suppermimic_trampoline/eval/eval_suppermimic_trampoline_sim2sim.py \
  --run-suite all \
  --output results/trampoline/suppermimic_l1_sim2sim
```
