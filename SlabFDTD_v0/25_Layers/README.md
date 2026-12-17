# 25　统一分层模型与透射验证

[总目录](../README.md) · [报告](05_Results/Z01_100k/analysis/report.html) · [比较表](05_Results/Z01_100k/analysis/comparison.csv) · [模型说明](03_Models/README.md) · [开发说明](07_Docs/开发说明.md) · [实验总结](07_Docs/实验总结.md)

**改剖面时从这个阶段开始。** 复制 [three.csv](03_Models/three.csv) 并更名，保持沿低 z 至高 z 共 150 格。每段可分别指定厚度、两端电子密度、幂指数和碰撞频率。只改 CSV 无需编译。四个正式模型的平均电子密度为 1.11×10¹⁹ m⁻³，碰撞频率为 2 GHz。

在本阶段的 `02_MATLAB` 文件夹打开新 MATLAB 会话。各行可单独运行。新实验使用新的批次名。

```matlab
validate_profiles
reference_test
M = analyze_layers('Z01_100k');                % 复算 10 万步，刷新分析目录
run_layers('test25',{'example_variable_nu'},100)
run_layers('repeat25',{'three','uniform','ten','continuous'},100000)
```

[理论](02_MATLAB/layer_theory.m)和 [FFT 比较](02_MATLAB/compare_layers.m)按同位置真空谱归一化。v0 使用已核对的 26 前 10 万步复算，保留每组模型、几何、原始运行状态和理论结果。4 份分模型 result.mat 可由分析命令再生成。原版 Python 审计读取全部通道，恢复原始数据后才能完整执行。新仿真的 40+2 路输出和核心求解器未改。
