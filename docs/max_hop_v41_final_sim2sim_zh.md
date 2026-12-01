# Go2 连续跳高终局策略的 C++ 仿真

两套权重来自训练提交 aeace382，种子 42，第 4999 轮（共 5000 轮）。配置目录为 `policies/go2/trampoline/`。从训练仓用 `scripts/export_policy.py` 按对应任务导出，ONNX 内含观测归一化。每个模型在 CPU 上用 32 个随机输入与 PyTorch 对照，最大动作绝对误差均小于 0.000010。

| 场景 | 策略配置 | ONNX | checkpoint SHA-256 | ONNX SHA-256 |
| --- | --- | --- | --- | --- |
| L1 弹簧床 | config_max_hop_l1_v41_4999.yaml | policy_max_hop_l1_v41_2ms_s42_4999.onnx | 56d42605a13bcc464c7d601c2aead19039418a4a05fc779502f6773905c8e27e | f5ffa4b3cd71e05bd94dc0222d0b023558e3c4138db5fad1ac306ed1e9a7448d |
| 硬地 | config_max_hop_ground_v41_4999.yaml | policy_max_hop_ground_v41_2ms_s42_4999.onnx | b3a3f80a0ec421ce56592abf790b94db48798da29251e956a07bd50f1190af00 | 611394579adc7ca1052672748631bbe6ea85400529e82e996460c3ac6343dacf |

从 unitree_ws 根目录复现两次闭环试跑。评测器使用本机回环和独立 ROS 域。每局先站起、切换策略、等待 0.6 秒，再短按 A，连续观察 20 秒。

```bash
p=src/legged_rl_deploy/policies/go2/trampoline
out="$PWD/results/trampoline/maxhop_v41_final_view"
python3 "$p/eval/eval_max_hop_cpp.py" --run-mode single --name l1 --output "$out" --domain-id 108 --surface-kind bed --bed l1 --policy-rel "$p/config_max_hop_l1_v41_4999.yaml" --bus-voltage 32.25 --tap-a --duration-s 20 --trials 1 --record-videos
python3 "$p/eval/eval_max_hop_cpp.py" --run-mode single --name ground --output "$out" --domain-id 109 --surface-kind ground --bed ground_001 --policy-rel "$p/config_max_hop_ground_v41_4999.yaml" --bus-voltage 32.25 --tap-a --duration-s 20 --trials 1 --record-videos
```

两局均完成。蹦床确认腾空 19 次，稳态机身顶点 1.355 m，离床心最远 0.232 m；硬地确认腾空 24 次，稳态机身顶点 0.813 m。均未断电，最大关节越限分别为 0.1386 和 0.0891 rad，两者实机门槛均为红灯。蹦床试跑没有逐足相对局部床面的净空指标，无法判定穿床。录像在输出目录的 videos/l1.mp4 与 videos/ground.mp4。
