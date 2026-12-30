# R1 SuperMimic 全身跟踪部署包（`r1_flat_lafan40_s42_step100k`）

本目录是 Unitree R1（24 自由度）全身运动跟踪策略在 `legged_rl_deploy` 中的部署包，
来自 `humanoid-trampoline` 的 `SuperMimic-GenCoord-R1-Flat` 训练线（启智任务
`job-f2708398-2284-46ba-b944-810cb2a6d801`，运行名 `r1_flat_gencoord_lafan40_g2r_s42_h202`，
最终检查点 = 10 万个采集步 / 4.10 亿环境步）。由
`humanoid-trampoline/scripts/export_r1_supermimic_deploy_bundle.py` 生成，检查点与每个文件的
SHA256、一致性校验结果见 [manifest.json](manifest.json)。

> sim2sim 只是部署前诊断，不构成真机安全证明。`config_fallAndGetUp1_subject1.yaml` 是仅限仿真的倒地-起身参考，
> `dance2_subject4` 在约 58.6 s 之后参考本身进入地面翻滚动作，二者都不要在真机上跑。

## 1. 目录内容

| 文件 | 作用 |
| --- | --- |
| `models/r1_supermimic_motion_actor.onnx` | 精简策略：`obs[1,1320] -> actions[1,24]`，不内嵌动作库（训练侧 `policy_motion.onnx` 内嵌了 44 万帧，44 MB） |
| `motions/<clip>.npz` | 10 条 [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)（许可 CC BY-NC-ND 4.0；G1→R1 通道）片段的开头一段，训练关节顺序、50 Hz，只保留骨盆位姿。原 8 条各取前 60 s；2026-12-13 追加的真机候选 `dance1_subject2` 取前 25 s、`dance2_subject3` 取前 65 s（见第 7 节） |
| `config_<clip>.yaml` | 每条片段一个单策略部署配置（FixStand 覆盖为 T 姿态，见下） |
| `parity/mimic_window_fixture.npz` | 用训练侧目标函数算出的"部署语义"目标窗口，供 C++ `mimic_window_check` 比对 |
| `eval/eval_r1_tracking_sim2sim.py` | 自动 C++ sim2sim 评测器 |

## 2. 观测 / 动作契约

- 策略频率 50 Hz（`policy_dt=0.02`），低层与仿真 2 ms（`decimation=10`），与训练一致。
- `obs` 前 780 维：10 帧本体历史，**按项排列、最旧在前**（mjlab 原生布局）：
  重力投影 3、IMU 角速度 3、关节角减默认姿态 24、关节角速度 24、上一步动作 24。
- `obs` 后 540 维：参考动作的**未来窗口**，取第 `t, t+5, ..., t+45` 帧（0.9 s 前瞻，越过片段末尾时截断到最后一帧）：
  先是每帧 `[关节角 24, 关节角速度 24]` 共 480 维，再是每帧"参考骨盆姿态相对当前骨盆姿态"的 rot6d 共 60 维。
  不含任何世界坐标位置，所以真机不需要动捕定位；参考的初始朝向在 START 时对齐到机器人当前朝向。
- 动作：`q_target = action * R1_ACTION_SCALE + q_default`，PD 增益与训练 `r1_constants.py` 相同。
- 这个多帧窗口由本仓新增的 `mimic.params.window: {frames: 10, stride: 5}` 实现；不写 `window` 时仍是旧的单帧行为（Go2 / G1 配置不受影响）。

## 3. 为什么 FixStand 是 T 姿态

全部 LAFAN1 片段第一帧都是 T 姿态（肩外展约 ±1.6 rad、肘约 1.3 rad），训练时机器人总是从参考状态初始化。
因此这些配置用顶层 `FixStand.q` 把腿和腰保持在默认站姿、双臂摆到 8 条片段首帧的镜像均值 T 姿态，
让 START 交接时机器人与片段第一帧基本一致。kp/kd 沿用 `unitree_lowlevel/config/r1.yaml`。

## 4. 已做的验证

1. 精简 ONNX 与 PyTorch actor 最大误差 `4.5e-6`，与训练侧 `policy_motion.onnx`（`time_step=0`）完全一致（`0.0`）。
2. C++ 目标窗口一致性：`mimic_window_check` 对全部 10 条片段各 120 步、随机初始朝向 + 姿态扰动，最大误差 `6.6e-7`
   （2026-12-13 追加两条后重跑；原 8 条的校验数据逐字节未变）。

   ```bash
   cd /home/rkz/code/unitree_ws && source install/setup.bash && export WORKSPACE=$PWD
   ./build/legged_rl_deploy/mimic_window_check src/legged_base/config/r1_24dof-config.yaml \
     src/legged_rl_deploy/policies/r1/mimic/supermimic/r1_flat_lafan40_s42_step100k 10 5 \
     walk1_subject1 run1_subject2 sprint1_subject2 jumps1_subject1 dance2_subject4 \
     fight1_subject2 fightAndSports1_subject1 fallAndGetUp1_subject1 dance1_subject2 dance2_subject3
   ```
3. Go2 `suppermimic_mocap1206_10in1_w3c4_hwsafe` 多策略配置仍能正常加载（`input_dim=1290`）。

## 5. 自动 C++ sim2sim（2026-12-13 EST）

完整 C++ 栈：`unitree_mujoco`（R1，2 ms，`eval_r1.yaml` 吊带调度）+ `unitree_lowlevel` R1Adapter + `legged_rl_deploy`。
每条片段：reset（吊带承重约 96%）→ L2+A FixStand → START → 0.5 s 线性卸掉吊带 → 记录 60 s。
终止判据与训练一致：骨盆高度偏离参考 > 0.25 m（`anchor_pos`）或重力投影 z 分量偏离参考 > 0.8（`anchor_ori`）。

```bash
cd /home/rkz/code/unitree_ws && source /opt/ros/jazzy/setup.bash && source install/setup.bash
export WORKSPACE=$PWD NetworkInterface=lo ROS_DOMAIN_ID=<空闲非零> RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="lo" multicast="false" /></Interfaces></General></Domain></CycloneDDS>'
python3 src/legged_rl_deploy/policies/r1/mimic/supermimic/r1_flat_lafan40_s42_step100k/eval/eval_r1_tracking_sim2sim.py \
  --output results/r1/<新目录> --duration 60
```

结果 `results/r1/supermimic_flat_lafan40_s42_step100k_sim2sim_20261213_60s_v3/`：

| 片段 | 存活 / 60 s | 关节 RMS（°，按 START 时刻对齐 / 常数时延对齐） | 骨盆高度误差 | 60 s 末水平漂移 |
| --- | --- | --- | --- | --- |
| walk1_subject1 | 60.0 | 3.3 / 3.0 | 0.8 cm | 18 cm |
| run1_subject2 | 60.0 | 8.6 / 8.2 | 1.7 cm | 64 cm |
| sprint1_subject2 | 60.0 | 4.5 / 3.9 | 1.1 cm | 38 cm |
| jumps1_subject1 | 60.0 | 4.7 / 3.9 | 1.7 cm | 77 cm |
| dance2_subject4 | 59.65（`anchor_pos`，参考进入地面翻滚段） | 5.4 / 4.5 | 1.3 cm | 86 cm |
| fight1_subject2 | 60.0 | 5.1 / 4.3 | 1.2 cm | 111 cm |
| fightAndSports1_subject1 | 60.0 | 6.0 / 5.1 | 1.7 cm | 81 cm |
| fallAndGetUp1_subject1（仅仿真） | 60.0 | 6.3 / 5.9 | 2.1 cm | 71 cm |

注意：

- 水平漂移是开环累积量：策略没有任何世界位置输入，只跟关节和姿态，这是设计使然。
- `_v2` 目录中 `sprint1_subject2` 曾在 45.4 s 触发 `anchor_pos`（22 s 附近倾角 58° 后恢复）；实时 DDS 闭环不完全可重复，
  冲刺片段处在边缘，真机前应多次重复。`_v2` 的关节 RMS 因评测器取 START 时刻偏晚约 170 ms 而偏大，已在 `_v3` 修正。
  `_60s`（v1）用了绝对倾角/高度阈值，会把下蹲、踢腿误判为摔倒，已作废。
- 训练侧 MuJoCo-Warp 评测（10 s 窗口、参考状态初始化）关节 RMS 为 3.5–4.9°；这里从 T 姿态起步、连续 60 s，
  `run1_subject2` 明显偏大（手臂误差为主），其余同一量级。

## 6. 手动可视化

不提供启动脚本（工作区约定）。终端 1：
`ros2 run unitree_mujoco unitree_mujoco --config "$PWD/src/unitree_mujoco/simulate/config/r1.yaml"`（带手柄与窗口，
`7/8` 收放吊带、`9` 开关吊带）；终端 2：
`ros2 run legged_rl_deploy legged_rl_deploy_node lo src/legged_rl_deploy/policies/r1/mimic/supermimic/r1_flat_lafan40_s42_step100k/config_walk1_subject1.yaml`。
按 `L2+A` 进入 FixStand（双臂抬成 T 姿态），用 `8` 放低到脚刚着地，按 `START` 开始跟踪，随后按 `9` 撤掉吊带；`SELECT` 回 FixStand。

## 7. 真机候选舞蹈（2026-12-13 EST 追加）

为第一次真机全身跟踪测试追加了两条舞蹈。筛选条件是：活动范围不超过直径约 1.5 m（实验室空间小），
允许抬腿和小跳，不触地、不大幅弯腰。筛选数据和预览视频见
`humanoid-trampoline/doc/r1_hw_dance_candidate_selection_zh.md` 第 6 节。

| 配置 | 片段长度 | 动作 | 活动范围 |
| --- | --- | --- | --- |
| `config_dance1_subject2.yaml`（A） | 前 25 s | 大幅摆臂、高抬腿（脚抬约 26 cm）、连续转身，不跳 | 0.93 × 1.02 m |
| `config_dance2_subject3.yaml`（B） | 前 65 s | 前 30 s 平缓热身，30–65 s 约 36 次低幅小跳加转身 | 0.84 × 1.35 m |

- 两条都从片段第 0 帧（T 姿态）起步，沿用其余配置的 T 姿态 FixStand。首帧与 FixStand 的关节差：
  A 腿 0.24 rad、臂 0.21 rad；B 腿 0.26 rad、臂 0.16 rad。都在原 8 条的范围内（腿 0.12–0.50、臂 0.08–0.35 rad）。
- 导出方式：`export_r1_supermimic_deploy_bundle.py --append True --clips "('dance1_subject2:25', 'dance2_subject3:65')"`。
  只追加动作文件，ONNX、原 8 条动作和一致性结果都没动，`manifest.json` 已更新文件 SHA256。
- 片段播完后，参考会停在最后一帧，这种状态训练时没见过。真机上要在片段结束前按 `SELECT` 回 FixStand。
- B 在约 0–30 s 的热身段里有一次疑似"脚浮空"的重定向瑕疵（离地 0.40 s，但骨盆只起伏 9 cm）。
  sim2sim 和真机上要留意那一刻的落脚。

自动 sim2sim（两条片段长度不同，所以分两次运行，`--duration` 设成片段长度）：

```bash
python3 src/legged_rl_deploy/policies/r1/mimic/supermimic/r1_flat_lafan40_s42_step100k/eval/eval_r1_tracking_sim2sim.py \
  --output results/r1/supermimic_flat_lafan40_s42_step100k_hwdance_A_<日期> --clips dance1_subject2 --duration 25
python3 src/legged_rl_deploy/policies/r1/mimic/supermimic/r1_flat_lafan40_s42_step100k/eval/eval_r1_tracking_sim2sim.py \
  --output results/r1/supermimic_flat_lafan40_s42_step100k_hwdance_B_<日期> --clips dance2_subject3 --duration 65
```

手动可视化同第 6 节，把配置换成 `config_dance1_subject2.yaml` 或 `config_dance2_subject3.yaml` 即可。
