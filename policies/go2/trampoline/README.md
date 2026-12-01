# Go2 trampoline

`config.yaml` 部署 mjlab 的单网络蹦床指令链：站立、蓄能起跳、九种跳跃/空翻、缓冲、站稳。
当前硬件候选权重是 `policy_chain_deploy_2ms_s42_11250.onnx`（2 ms 对齐）。

> **重要区分（2026-11-11）**：`policy.onnx` 是 MJ35 **5 ms** 模型（15.206408 kg 训练资产、
> native position actuator）。把它直接放进 **2 ms / 16.514412 kg / PGS / explicit PD** 的部署
> 场景，站不住是预期，主要来自训练/部署仿真不匹配，不是单纯初始站姿训练缺口。2 ms 对齐模型是
> `policy_chain_deploy_2ms_s42_11250.onnx`，`START` 后直接由策略接管也能站住。录失败对比时用
> `config_chain_deploy_2ms_mj35_nopatch.yaml`（旧 MJ35）作为失败例。

## 部署基线：模型质量与物理步长

- **推荐基线**：`scene_trampoline.xml` + `go2.xml`，固定 `timestep=0.002`、PGS、`implicitfast`。
- `go2.xml` 的源码记录为 `<!-- total mass: 16.514412 kg, hw: 16.45 kg -->`
  （`unitree_mujoco/unitree_robots/go2/go2.xml:67`；该行随 rotor/foot 质量提交
  `fba3050` 于 2026-09-02 加入）。**16.45 kg 是硬件记录，16.514412 kg 是该修订的
  模型显式质量**，两者相差 0.064412 kg（约硬件的 0.392%）。仓库没有称重照片、
  日期、秤精度、电池/负载清单，因此只能表述为“源码记载的硬件重量”。
- 弹簧床直径 420cm（算弹簧），386cm（实际可踩），一圈72根弹簧，高 85cm
- 训练资产的诊断场景（`scene_trampoline_training.xml` / `go2_training_trampoline.xml`，
  显式体质量求和 **15.206408 kg**）已于 2026-11-11 随 implicit-PD 实验一起移除。
  它曾用于说明训练资产比硬件记录轻约 1.244 kg（7.56%）：那是“训练资产对齐”而不是
  “硬件标定”，不能作为质量基线。
- 训练环境本身使用 5 ms/Newton（`unitree_rl_mjlab-trampoline` 的 `env_cfg.py`）；
  那是训练时钟的历史值，不是部署建议。部署统一为 2 ms。
- ONNX 未改动；`policy.onnx` SHA256 为
  `d1d0ba2baae1b48dbbc057e46d0d77bc41f54c2539bba86809213efc9387a8f7`。
  检查点 `model_12000.pt` 的 SHA256 是
  `2644fa640a14477184f44c789feb7532c4aab09a9745bccad6900cdae76ea3ff`（两者不是同一文件）。
- `ll_dt: 0.005` 是低层命令周期，不是 MuJoCo 物理步长；物理步长由场景
  `timestep` 决定，当前为 0.002。

模型来源与导出：

- 模型来源：`/home/rkz/code/unitree_rl_mjlab-trampoline/logs/remote/MJ35/model_12000.pt`。
- 训练仓库：`Renkunzhao/unitree_rl_mjlab`，分支 `go2-trampoline`；MJ35 训练提交 `7f3bc2d5`，配方后来合入默认配置 `974d209`。
- ONNX 包含经验归一化 `(obs - mean) / (std + 0.01)` 和确定性 actor；不需要额外权重文件。ONNX 未因本次 2 ms 对照而改动。

## 启动

以下命令在 `/home/rkz/code/unitree_ws` 下运行。新增了 `trampoline_command` 观测项，需要先重新编译：

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
colcon build --packages-select unitree_lowlevel unitree_mujoco legged_rl_deploy --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
source install/setup.bash
```

仿真终端（连接手柄，默认 `/dev/input/js0`；使用统一标准 `eval_go2.yaml`，默认 `l2_r3` 73 节点 L2 网且不开启 `boost`，可用 `--bed` 切换）：

```bash
source src/unitree_lowlevel/scripts/setup.sh lo jazzy
# 默认：73 节点 L2 细网格（scene_trampoline.xml + beds/l2_r3_rim36_cable.xml，不开启 boost）
ros2 run unitree_mujoco unitree_mujoco \
  --config "$PWD/src/unitree_mujoco/simulate/config/go2.yaml" \
  --eval "$PWD/src/unitree_mujoco/simulate/config/eval_go2.yaml"

# 名义 L1 蹦床（scene_trampoline.xml + beds/l1_p72_r193.xml）
ros2 run unitree_mujoco unitree_mujoco \
  --config "$PWD/src/unitree_mujoco/simulate/config/go2.yaml" \
  --eval "$PWD/src/unitree_mujoco/simulate/config/eval_go2.yaml" \
  --bed l1

# L2 中等网格（43 节点，scene_trampoline.xml + beds/l2_r2_rim24_cable.xml）
ros2 run unitree_mujoco unitree_mujoco \
  --config "$PWD/src/unitree_mujoco/simulate/config/go2.yaml" \
  --eval "$PWD/src/unitree_mujoco/simulate/config/eval_go2.yaml" \
  --bed l2_43

# 其它可选 --bed：l2_61（61 节点 L2）、3x3（传统 3x3 蹦床）、ground（平地）或纯床面 .xml 路径
# 如需 2.0x 仅仿真包络对照，追加 --boost
```

> **足端接触与预紧 L1 / L2 场景参数提示（2026-11-26 已同步 XML）**：
> - **足端接触规则（2026-11-26 已定并同步 XML）**：L1/L2 四足碰撞体（仅足端 `FL`/`FR`/`RL`/`RR`，`priority="1"`，机身与腿维持默认 `0.02 s`）统一采用 `timeconst = 0.01 s`（`solref="0.01 1"` + 高阻抗 `solimp="0.9 0.99 0.001 0.5 2"`），后续若仍出现任何穿床需立即报告（尤其关注 73 节点 L2 `r3_rim36` 外圈三角）。部署侧 `go2_trampoline.xml`（原 `go2_l1_trampoline.xml`）与训练侧镜像 `go2_l1_trampoline_deploy.xml` 现均已同步为四足 `solref="0.01 1"`（基座 `go2.xml` 与 `go2_trampoline_deploy.xml` 保留默认 `0.02 s` 以兼容冻结 `PPO01` 合约）。
> - **L2 选型定案（2026-11-26 已定）**：L2 正式使用**单向 `cable` + 高阻抗**（取代双向 `<edge equality>`）；**训练先不带 L2**（专注 L1），**部署端在 `scene_trampoline.xml` 下经 `--bed` 内存动态加载 `beds/` 内的 43 / 61 / 73 三套 L2 纯床面**供跨拓扑测试与可视化对照（参数暂均为 `1000/100/6/96`，属`建议值，未经用户确认`）。本机 `MuJoCo 4.0.0`（`2000` 步 `PGS/Elliptic/ImplicitFast/dt=2 ms`）均稳超实时：
> - `--bed l1`（`go2_trampoline.xml` + `beds/l1_p72_r193.xml`）：单中心自由节点 + 72 根径向弹簧，暂定名义参数 `k_s=1450 N/m`、`T0=100 N`、`m_eff=1.0 kg`、`c_z=20 N·s/m`（`建议值，未经用户确认`），每步 `440.8 µs`（**`4.54×`** 实时）。
> - `--bed l2_43`（43 节点，`r2_rim24` + `beds/l2_r2_rim24_cable.xml`）：`24` 根等效外圈弹簧 + `102` 根单向 `cable` + `129` 条 `<fixed>` 阻尼腱，每步 `816.4 µs`（**`2.45×`** 实时）。
> - `--bed l2_61`（61 节点，`r3_rim24` + `beds/l2_r3_rim24_cable.xml`，2026-11-26 新增）：`24` 根等效外圈弹簧 + `156` 根单向 `cable` + `183` 条 `<fixed>` 阻尼腱，每步 `811.8 µs`（**`2.46×`** 实时）。
> - `--bed l2_r3`（73 节点，`r3_rim36` + `beds/l2_r3_rim36_cable.xml`）：`36` 根等效外圈弹簧 + `180` 根单向 `cable` + `219` 条 `<fixed>` 阻尼腱，每步 `844.8 µs`（**`2.37×`** 实时）。
> - **全回弹谱注记（2026-11-26 已定规则）**：筛床与测试不按回弹率排除高/低或 `< 0.75` 更闷的床（改为按 `e@1m` 标注并按需选档：`mat_damping = 120–220` 对应更闷 `0.62–0.75`，`96` 对应低恢复 `~0.77`，`5–20` 对应高回弹 `0.90–0.94`）。当前部署包内 L2 XML 仅含 `mat_damping = 96` 一档（`建议值，未经用户确认`），高/更闷回弹测试床待后续按需导出补充。
> - 以上 L1 / L2 场景均未用于当前默认权重训练，且切换 `l1 -> l2` 会同时包含“单节点 → 多节点拓扑”与“1450 → 1000 N/m”两组差异；sim2sim 结果仅供跨域诊断，不证明真机安全。

另开终端启动策略：

```bash 
cd /home/rkz/code/unitree_ws
./src/legged_rl_deploy/scripts/run.sh lo jazzy \
  ros2 run legged_rl_deploy legged_rl_deploy_node lo \
  src/legged_rl_deploy/policies/go2/trampoline/config.yaml
```

确认程序提示后，`L2+A` 进入 FixStand；松开组合键，站稳后按 `START`，策略立即接管并负责保持站姿。
部署端**没有**待命零动作阶段：`hold_stand_until_hop` 及其两个状态位已删除。初始站姿在训练侧
用 `initial_stand` 让策略在激活状态下学习；`START` 后若姿态下沉，应检查策略与场景是否对齐，
而不是在部署端加补丁。
曾试验「待命时运行站姿策略以填充真实 `last_action_`/history」，2 ms 实测（2026-11-11）
把首个 hop 顶点压到约 0.95 m、entry hop 普遍失败，该实验已放弃。

## max_hop 连续最高跳（L1 蹦床，实机流程，2026-11-29）

配置 `config_max_hop_l1.yaml`，策略为 `policy_max_hop_l1_v41_2ms_s42_3000.onnx`（训练仓库 `aeace38`，L1 v4.1 第 3000/5000 轮；训完后只需把 `model_path` 换成终局 ONNX）。

```bash
cd /home/rkz/code/unitree_ws
./src/legged_rl_deploy/scripts/run.sh lo jazzy \
  ros2 run legged_rl_deploy legged_rl_deploy_node lo \
  src/legged_rl_deploy/policies/go2/trampoline/config_max_hop_l1.yaml
```

| 步骤 | 操作 | 说明 |
| --- | --- | --- |
| 1 | `L2+A` | 低层 FixStand 站起 |
| 2 | `START` | 策略接管，处于等待指令（WAIT）。v4.1 训练时 WAIT 就由策略控制（`policy_wait`），可以站任意时长 |
| 3 | **按一下 `A` 再松开** | 指令锁存为连续跳，松手不会停 |
| 4 | 停止：`SELECT` 回低层 FixStand，紧急时 `L2+B` | 策略没有学过"停跳站稳"，**不要靠松开 A 停**；本配置下松开 A 也不会停 |

- 锁存由 `joystick_buttons.params.latch: true` 实现（`policy_slot.cpp`，2026-11-29 新增，默认关闭，不影响其他配置）。按 `START` 让策略复位时锁存一并清零。
- 未锁存（旧行为）时松开 A，指令会回到 WAIT：这在训练中从未出现，C++ sim2sim 中第 10 s 松手的 4 局全部摔倒。
- 只在蹦床上用：本策略只在 L1 蹦床上训练过。
- 仿真校验记录：`unitree_ws/results/trampoline/max_hop_l1_hw_prep_20261129/`（视频索引 `videos/README.md`）；训练仓库 `doc/experiments/qz_maxhop_v41_20261129/README.md`。

## 手柄指令

| 按键 | 指令 |
|---|---|
| A | 原地跳 / 空翻后的缓冲跳 |
| B | 收跳并站稳 |
| 方向键 ↑ / ↓ / → / ← | 前 / 后 / 右 / 左翻一周 |
| 按住 L1，再按方向键 | 对应方向翻两周 |
| SELECT | 返回低层 FixStand |
| L2+B | 低层急停 |

指令在按下时更新，松开后保持；L2 组合键不发送蹦床技能指令。
按训练中的衔接顺序使用：**站立 → A 起跳 → 空翻 → A 缓冲跳 → B 站稳**。
在起跳后、下一次触床前提前给下一条指令；站稳至少 2 秒后再起跳。
本配置是人工切换指令；空翻后需手动切回 A，避免一直重复同一空翻。
自动复现、逐技能测试和完整缓冲/站稳流程见 [自动 sim2sim](eval/sim2sim_trampoline_evaluation.md)。

`trampoline_command.params.heights` 分别设置原地跳、单周、两周的世界坐标顶点高度（米），默认均为 1.3。
训练范围分别为 `[0.5, 1.3]`、`[0.7, 1.3]`、`[1.0, 1.3]`；超范围配置会拒绝加载。

## 接口与验证

- 50 Hz 策略、200 Hz 低层；关节按 FL/FR/RL/RR，每腿 hip/thigh/calf，配置映射到硬件顺序。
- 输入 `[1,1046]`：command(10)、gravity(3)、angular velocity(3)、relative q(12)、dq(12)、last action(12)，**每项各自 20 帧、从旧到新**，最后附加 6 个零。首次历史重复首帧。
- 输出 `[1,12]` 为原始动作；PD 目标为 `action * scale + default_pose`，不裁剪目标；只有 last action 观测裁剪到 ±100。
- 编译通过；64 组输入的 ONNX/PyTorch 最大误差 `2.98e-6`。实际 C++ 部署器 32 帧历史/关节映射与参考最大误差 `1.19e-7`，与 Python ORT 动作输出一致；手柄编码、短按保持、重置和非法高度检查通过。
- ROS/MuJoCo 闭环调试结果及复现命令见上述自动 sim2sim 文档。当前推荐场景是
  `scene_trampoline.xml`（`go2.xml`，2 ms，显式 motor PD）；历史 5 ms 训练资产/
  隐式 PD 数字仅作对照，不再作为部署基线。

仓库当前忽略 `*.onnx`；模型已放在本目录，复制部署时请同时带上它。
