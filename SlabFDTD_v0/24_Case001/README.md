# 24　固定三层基准

[总目录](../README.md) · [报告](05_Results/Case001_100k/analysis/report.html) · [实验小结](07_Docs/实验总结.md) · [网格](03_Models/Case001/README.md) · [实现](07_Docs/开发说明.md) · [坐标复核](05_Results/Case001_100k/analysis/coordinate_metrics.csv)

**用途**　检查三层 TM 理论、二维投影到三维的探针位置，以及历史 E03 复现。主程序为 [TF23D](01_CUDA/kernel.cu)，输入为 [Case001.in](04_Cases/Case001.in)。三层等厚，低 z 至高 z 的密度比为 1、0.1、0.01。角度和网格固定。

在本阶段的 `02_MATLAB` 文件夹打开 MATLAB R2024b。以下命令分别用于复算和新实验，按需执行。直接调用分析会刷新该批次的表格和图片。保留初始版本时可用根目录的 `python verify_v0.py --replay`。

```matlab
M = analyze_case001('Case001_100k');           % 读已有记录
run_case001('test24',100,3e19,2e9);            % 100 步接口检查
run_case001('repeat24',100000,3e19,2e9);       % 运行新的一对真空与介质
```

v0 复算用到第 6、7、14、20 列的信号。两份 40 通道二进制文件与 25 对应场景哈希相同，因而共用 26 的前 10 万步。新批次仍读取本批次的原始文件。历史逐列误差表和坐标对齐表已保留。需要重新执行 `verify_case001`、`analyze_case001('historical')` 或 `verify_probe_fft.py` 时，先按根目录说明恢复原始输入。辅助二维坐标核验程序位于 [D2_projection](06_Validation/D2_projection)。

模型初始化在本阶段求解器内部完成。00_Original 中的母版源码用于阅读。母版使用的旧大模型留在原工程，运行 24 阶段本身无需它。
