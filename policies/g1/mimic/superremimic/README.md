# G1 SuperReMimic（29 自由度，平地舞蹈跟踪）

[SuperReMimic](https://github.com/yhx1203/SuperReMimic) 的复现权重（训练 28000 次迭代），带两段舞蹈。**只在仿真里测过，没有上过真机。**

| 按键 | 动作 |
|---|---|
| R1 + A | `dance1_subject2`，前 25 秒 |
| R1 + B | `dance2_subject3`，前 65 秒 |
| R2 + A | 回到 `velocity`（站立、行走） |
| SELECT | 回 FixStand |
| L2 + B | 阻尼急停 |

## 仿真运行

两个终端都在工作区根目录，先 source ROS 和 `install/setup.bash`，并设置 `WORKSPACE="$PWD"`、同一个 `ROS_DOMAIN_ID` 和回环网口。

```bash
# 终端 1：仿真
ros2 run unitree_mujoco unitree_mujoco --config "$PWD/src/unitree_mujoco/simulate/config/g1.yaml"
# 终端 2：控制器
ros2 run legged_rl_deploy legged_rl_deploy_node lo src/legged_rl_deploy/policies/g1/mimic/superremimic/multi-policies.yaml
```

1. L2 + A 进入 FixStand，等动作完成。在仿真窗口按 8 逐步放低吊带，直到双脚着地。
2. 摇杆回中，按 START 进入 `velocity`，再按 9 松开吊带，确认能站稳。
3. 按上表触发舞蹈。每次都从头播放，结束后停在最后一帧，用 R2 + A 退出。

## 模型

- `g1_28000.onnx`，70 MB，SHA-256 `1d0d1db3a6f4d138e77ed6595098409dfdefb7fbcbae90ede94f0792df16d802`。
- 低层 500 Hz，策略 50 Hz。每帧输入 94 维：关节位置、关节速度、机身角速度、骨盆姿态、上一步动作。
- 历史、朝向对齐和两段参考动作都在 ONNX 里，不需要另外的动作文件。

## 许可

参考动作来自 [LAFAN1 的 G1 重定向数据](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)，许可为 CC BY-NC-ND 4.0，动作和由它得到的内容受该许可约束。
