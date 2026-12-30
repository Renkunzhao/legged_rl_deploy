# G1 SuperMimic（29 自由度，平地动作跟踪）

一个网络跟踪外部给的参考动作，换动作只要换 `motions/` 里的文件，不用重新训练。目前没有查到真机测试记录，请当作**只在仿真里用过**。

## 来源

**策略是我们自己训练的，不是作者发布的权重。** 训练用 [SuperMimic](https://github.com/HybridRobotics/supermimic) 公开的源码和配方（提交 `278681e`），文件名里的 `up` 就是“上游配方”。两个策略都在平地上训满 32 万步，种子 42。

| 权重 | 训练数据 | 训练任务 | SHA-256 前 12 位 |
|---|---|---|---|
| `g1_supermimic_lafan_up.onnx` | LAFAN1 的 40 段动作 | `g1sm-1213-lafan-up-a-h119` | `63ae4f814413` |
| `g1_supermimic_bones_up.onnx` | BONES-SEED 的约 12.96 万段动作，不含 LAFAN1 | `g1sm-1214-bones-up-b-h202` | `526d26be923f` |

训练设置和完整评测在 `humanoid-trampoline` 仓库的 `doc/experiments/g1_supermimic_20261213/`。

| 动作文件 | 来源 |
|---|---|
| `dance1_subject2`（25 s）、`dance2_subject3`（65 s） | [LAFAN1 的 G1 重定向数据](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)，取开头一段。LAFAN1 的许可是 CC BY-NC-ND 4.0 |
| `flip_360_*`，5 段 | [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed)，后空翻和单膝落地。**许可不允许转发，文件不在仓库里**，要自己准备 |

## 准备空翻动作

`multi-policies-flips.yaml` 要用到这些动作。先在 BONES-SEED 的页面同意协议并下载，再把下面的 CSV 转成同名的 `.npz`，放进 `motions/`：

| 动作 | 数据集里的文件 |
|---|---|
| `flip_360_001__A415`、`flip_360_011__A416` | `g1/csv/230531/<动作>.csv` |
| `flip_360_hero_landing_001__A304`、`_002__A304`、`_003__A304` | `g1/csv/230324/<动作>.csv` |

格式和 `motions/dance1_subject2.npz` 一样：50 Hz，包含 `fps`、`joint_pos`、`joint_vel`、`body_pos_w` 和 `body_quat_w`，后两项只有骨盆。

## 仿真运行

两个终端都在工作区根目录，先 source ROS 和 `install/setup.bash`，并设置 `WORKSPACE="$PWD"`、同一个 `ROS_DOMAIN_ID` 和回环网口。

```bash
# 终端 1：仿真
ros2 run unitree_mujoco unitree_mujoco --config "$PWD/src/unitree_mujoco/simulate/config/g1.yaml"
# 终端 2：控制器，舞蹈用 multi-policies.yaml，空翻用 multi-policies-flips.yaml
ros2 run legged_rl_deploy legged_rl_deploy_node lo src/legged_rl_deploy/policies/g1/mimic/supermimic/multi-policies.yaml
```

1. L2 + A 进入 FixStand，等动作完成。在仿真窗口按 8 逐步放低吊带，直到双脚着地。
2. 按 START 进入 `velocity`，再按 9 松开吊带，确认能站稳。
3. 按下表触发动作，结束后用 R2 + A 回到 `velocity`。SELECT 回 FixStand，L2 + B 阻尼急停。

| 按键 | 舞蹈 `multi-policies.yaml` | 空翻 `multi-policies-flips.yaml`，都用 BONES 策略 |
|---|---|---|
| R1 + A | LAFAN 策略，`dance1_subject2` | 后空翻 `flip_360_011__A416` |
| R1 + B | LAFAN 策略，`dance2_subject3` | 后空翻 `flip_360_001__A415` |
| R1 + X | – | 单膝落地 `hero_landing_001` |
| R1 + Y | – | 单膝落地 `hero_landing_002` |
| L1 + A | BONES 策略，`dance1_subject2` | – |
| L1 + B | BONES 策略，`dance2_subject3` | – |

`hero_landing_003` 没有接到按键上。

跳舞建议用 LAFAN 策略：它训练时见过这两段。训练仿真里从参考首帧开始，两个策略都能跳完，LAFAN 策略偏离参考位置最多 0.21 m 和 0.77 m，BONES 策略是 0.72 m 和 2.51 m。

## 换动作

`motions/*.npz` 是 50 Hz、`float32`，包含 `fps`、`joint_pos`、`joint_vel`（29 个关节）、`body_pos_w`、`body_quat_w`（骨盆）。放进新文件后，在 YAML 里照着已有策略加一段，改 `file` 和触发键。

## 策略接口

- 输入 1570 维：最近 10 帧的重力方向、角速度、关节位置、关节速度、上一步动作（930），加上未来 10 帧参考，每帧间隔 0.1 s（640）。输出 29 个关节目标。
- 控制器 200 Hz，策略 50 Hz。
- 朝向以**骨盆**为准，配置里必须写 `anchor: pelvis`，需要支持这个选项的 `legged_rl_deploy`。

## 许可

LAFAN1 重定向数据为 CC BY-NC-ND 4.0。BONES-SEED 有单独的许可协议，下载前需要登录同意，再分发条款尚未核对。**公开发布动作文件或权重之前要先确认。**
