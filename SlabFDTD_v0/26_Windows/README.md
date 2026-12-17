# 26　固定时间步长的记录时长对比

[总目录](../README.md) · [报告](05_Results/Z02_400k/analysis/report.html) · [主表](05_Results/Z02_400k/analysis/summary.csv) · [比较方法](07_Docs/方案与口径.md) · [实验总结](07_Docs/实验总结.md) · [低频核验](07_Docs/低频核验/低频数据与误差口径.md)

在本阶段的 `02_MATLAB` 中打开新会话。只读波形或已保存的表格时执行下列命令。

```matlab
S = v0_scene('three');                         % 400000 行 × 6 列
disp(S.fields)
load('../05_Results/Z02_400k/analysis/all_windows.mat','R')
disp(R.summary)
```

要复算整批可执行 `R = time_windows('Z02_400k');`。该命令刷新分析目录，HTML 可通过 `finish.ps1` 连同复核一起刷新。若想保留初始文件，优先从根目录执行 `python verify_v0.py --replay`。

完整 GPU 重跑需 5 次 40 万步。在本阶段的 `04_Cases` 中用 PowerShell 7 执行。建议保留至少 4 GB 空间。原实验总耗时约 14 小时 24 分钟。

```powershell
.\run_suite.ps1 -Name Repeat400k -Steps 400000
.\finish.ps1 -Name Repeat400k
```

`finish.ps1` 专用于原四种模型和原程序，要求模型顺序和输入快照匹配 Z01。新批次必须通过全部 42 路前 10 万步的 SHA-256 核对。重新编译的 EXE 可能改变哈希。需要改程序或模型时建议使用 25。只复核已有结果时，可在本阶段根目录运行 `python -B 06_Validation/verify_time.py Z02_400k`。
