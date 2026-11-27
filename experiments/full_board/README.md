# CRV 2023 整板入镜实验副本

本目录包含独立的四方法入口，共用实验台原有的天机机器人、相机、检测器和 CVG25 求解器。限制针对 20 × 15 cm 印刷棋盘的外缘。每次主动选点都预测四个外角，要求各角处于画面内且边距至少 8 px。每个深度层在符合条件的区域内重新铺设 7 × 5 个位置，退火提议使用相同边界。

首拍使用同一指令 1000。手眼外参首次可解前，用已拍图像的板位姿保守估计下一次固定朝向平移的允许距离。在板心检测失败、其他角点仍能定位标定板的情况下，该帧可用于判断视野，标定求解仍只使用有效板心观测。

在项目根目录执行以下命令，复用参考图库中关节指令一致的 RGB-D 与 TCP 记录，其他位置在 Isaac 内重新渲染。图库按指令比对，并核验机器人、相机安装、固定板和测试视点。

```powershell
python -m experiments.full_board.handeye.paired_experiment --backend isaac-live --full-board --reference-captures results/tianji/paired/20261127_094956_001707/captures --methods crv2023 crv2023_quality crv2023_anneal crv2023_quality_anneal --budget 48 --seeds 151 241 389 503
```

在命令中将 `--backend isaac-live --full-board --reference-captures results/tianji/paired/20261127_094956_001707/captures` 替换为 `--backend replay --full-board --captures results/tianji/full_board/20261127_103156_831591/captures`，可用本次受限实验的原图和冻结模型重算。[实验报告](../../benchmarks/tianji/crv_board_visibility/实验报告.md) · [全板约束实现](handeye/crv_board_visibility.py)
