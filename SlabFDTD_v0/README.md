# SlabFDTD v0　分层等离子体透射验证

2026-12-17　·　Windows x64　·　单卡 CUDA　·　MATLAB R2024b

**先完整解压，再双击 [index.html](index.html)。** 三个阶段的交互报告、图、表可以离线浏览。日后修改密度或碰撞频率，建议从 [25 的模型说明](25_Layers/03_Models/README.md) 开始。三个阶段保留各自的求解器和入口，归档波形由 26 统一保存。移动项目请一起移动三个目录。

| 阶段 | 解决的问题 | 计算与理论 | 已有结果 |
|---|---|---|---|
| [24 三层基准](24_Case001/README.md) | 固定三层与真空配对，检查 j=231 和 229.5 的投影取样 | [CUDA](24_Case001/01_CUDA/kernel.cu) · [MATLAB](24_Case001/02_MATLAB/analyze_case001.m) · [三层理论](24_Case001/02_MATLAB/theory_case001.m) | [报告](24_Case001/05_Results/Case001_100k/analysis/report.html) · [坐标比较](24_Case001/05_Results/Case001_100k/analysis/coordinate_metrics.csv) |
| [25 统一模型](25_Layers/README.md) | 五列 CSV 定义沿 z 的 150 格材料，比较四种剖面 | [CUDA](25_Layers/01_CUDA/kernel.cu) · [模型读取](25_Layers/01_CUDA/profile.hpp) · [运行入口](25_Layers/02_MATLAB/run_layers.m) · [分层理论](25_Layers/02_MATLAB/layer_theory.m) | [报告](25_Layers/05_Results/Z01_100k/analysis/report.html) · [比较表](25_Layers/05_Results/Z01_100k/analysis/comparison.csv) |
| [26 时窗比较](26_Windows/README.md) | 固定 Δt，用同一条 40 万步记录的前 10 万、20 万、40 万步比较 | [时窗](26_Windows/02_MATLAB/time_windows.m) · [透射比较](26_Windows/02_MATLAB/compare_layers.m) · [误差指标](26_Windows/02_MATLAB/time_metrics.m) · [独立核验](26_Windows/06_Validation/verify_time.py) | [报告](26_Windows/05_Results/Z02_400k/analysis/report.html) · [主表](26_Windows/05_Results/Z02_400k/analysis/summary.csv) · [低频与最大误差](26_Windows/07_Docs/低频核验/低频数据与误差口径.md) |

## 校验和复算

在解压后的 SlabFDTD_v0 根目录打开 PowerShell。按需选择一条命令即可。

```powershell
python -B .\verify_v0.py
```

上面只用 Python 3 标准库，校验发行文件，显示 `PASS v0 SHA-256`。首次复算推荐下面的命令。它需要 MATLAB、Python 3 和 NumPy，不调用 GPU。测试环境为 MATLAB R2024b、Python 3.13、NumPy 2.3.5。命令行应能找到 matlab.exe 和 python.exe。

```powershell
python -B .\verify_v0.py --replay
```

程序在 v0 旁新建 `v0_work_*`，留下本次表格、图、MAT、HTML 和 replay.log。完成时应显示 `PASS v0 replay: 113 CSV files`。校验采取与原表逐字节比较的严格标准，换软件版本时数值末位或文本格式变化也会报差异。校验只针对初始发行包，在新副本中开发可避免改动基线。

**可选的全通道核验**　如果保留了 24、25、26 三个原工程，可在同一位置执行下面的命令。它读取原文件并在新目录补回 52 个文件，建议预留 5 GB。源目录不同请改为这三个原工程的共同上级目录。

```powershell
python -B .\verify_v0.py --restore "D:\work3" --replay
```

完整模式还会重建 24 阶段的 historical_traces、coordinate_check、coordinate_metrics、coordinate_spectrum 四张表，对应 117 份 CSV。省去 `--replay` 可以仅恢复原探针。恢复工作用 [raw_sources.json](audit/raw_sources.json) 逐个检查来源和哈希。恢复目录用于继续分析，校验发行包始终在原 v0 目录执行。

## 运行新模型

在 MATLAB 新会话中将当前文件夹切换到 [25_Layers/02_MATLAB](25_Layers/02_MATLAB)，不要把三个工程递归加入路径。同名函数存在版本差异。以下两行分别为接口检查与正式计算示例，新批次名不可重复。

```matlab
run_layers('quick01',{'example_variable_nu'},100)
run_layers('test01',{'three','uniform','ten','continuous'},100000)
```

每批运行一次真空，再串行运行各介质。新实验保存全部原始探针。求解时需 PowerShell 7、适用的 NVIDIA 驱动和兼容显卡。发行程序为 RTX 3070、sm_86 的实验原件。仅修改 CSV 无需编译。修改 CUDA 后在相应 01_CUDA 目录执行 `pwsh -File .\build.ps1`，需要 Visual Studio C++ v142、CUDA 12.3 和 MSBuild 集成。重建会更换本地 EXE，建议在开发副本中执行。

## 归档数据的含义

- 24 保留早期 CUDA 和 MATLAB 源码、固定三层运行版、二维坐标复核程序及 E03 结果。25 与 26 的运行代码、EXE 和四个 CSV 均与各自正式批次快照一致。各目录保留独立副本，便于分别开发。v0 只调整归档读入、校验和文档，未改 CUDA 数值更新、理论公式、材料参数、时窗或误差计算。
- 26 保存真空和四个模型各 40 万步的 6 路双精度信号，共 1200 万个值。每个场景的 42 路信号前 10 万步与 25 逐字节一致。24 的真空和三层主探针 40 路与 25 逐字节一致。24 的两路对齐值另存于 25 的 00_Baseline。它们与 25 的对应值最大差为 4.94×10⁻³²⁴，按原值分别保存。
- 在 26_Windows/02_MATLAB 运行 `S = v0_scene('three');`，`S.sig` 依次为 B 点二维、三维、对齐二维，以及 A 点同样三个量。二维列已按投影方向取负，无需再变号。要导出五个场景的原始六列小端 double，在包根目录执行 `python -B 26_Windows/06_Validation/v0_signals.py signals_export`，输出目录须为新目录。
- `signals_v0.bin` 存储对 IEEE 754 位模式做六次无符号差分并按字节重排的结果，解码后校验整条记录和前 10 万步的 SHA-256。编码可逆，仅针对所选六路。完整 41 列 TXT、其余通道、重复 MAT、旧 ZIP、构建中间物及失败运行不放入压缩包。原 24 的母版大模型不参与三阶段正式复算。历史 status.json 中的哈希对应原始完整输出，检查 v0 文件请使用本包清单。
- 结果限定在 45° TM、110 GHz 高斯脉冲、三维 333³、二维 460×562 和原空间步长下。主统计取三时窗相同的 52 个原生频点。40 万步的原生间隔为 528 MHz。50 MHz 为补零或直接求和采样，低频误差和记录时长的影响见 [26 实验总结](26_Windows/07_Docs/实验总结.md)。归档复算及 100 步短测不证明物理收敛。

[验收记录](audit/验收.md) · [文件来源和改动](audit/files.csv) · [发行版哈希](audit/SHA256SUMS.txt) · [原始分析入口文本](audit/original) · [三阶段复算表清单](audit/replay_csv.json)
