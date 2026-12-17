# SlabFDTD v0 · 分层等离子体透射验证

本项目使用 CUDA 计算二维和三维电磁场，在 MATLAB 中将透射系数的幅度、相位与 TM 分层理论对比。实验采用 45° 斜入射、110 GHz 高斯脉冲，考察了四种电子密度剖面和三种记录时长。

**[下载 v0 压缩包（40.73 MiB）](https://github.com/huohuomiao/study/raw/refs/heads/main/SlabFDTD_v0.zip)**　·　[SHA-256 校验值](SlabFDTD_v0.zip.sha256)　·　[运行与复算说明](SlabFDTD_v0/README.md)　·　[验收记录](SlabFDTD_v0/audit/验收.md)

完整解压后双击 `SlabFDTD_v0/index.html`，即可离线浏览三个阶段的报告。也可以直接克隆本仓库，进入同名目录。两种方式得到的项目文件相同。

| 阶段 | 内容 | 入口 |
|---|---|---|
| [24 三层基准](SlabFDTD_v0/24_Case001) | 真空与三层介质配对，复核二维到三维的坐标投影 | [模型图](SlabFDTD_v0/24_Case001/05_Results/Case001_100k/model/model_grid.png) · [实验总结](SlabFDTD_v0/24_Case001/07_Docs/实验总结.md) |
| [25 统一分层模型](SlabFDTD_v0/25_Layers) | 通过 CSV 配置均匀、三层、十层和连续梯度模型 | [更换模型](SlabFDTD_v0/25_Layers/03_Models/README.md) · [分层理论](SlabFDTD_v0/25_Layers/02_MATLAB/layer_theory.m) |
| [26 时窗比较](SlabFDTD_v0/26_Windows) | 固定时间步长，对比前 10 万、20 万和 40 万步 | [误差主表](SlabFDTD_v0/26_Windows/05_Results/Z02_400k/analysis/summary.csv) · [低频核验](SlabFDTD_v0/26_Windows/07_Docs/低频核验/低频数据与误差口径.md) |

## 校验和复算

在 Windows PowerShell 中进入 `SlabFDTD_v0` 文件夹。第一条命令仅需 Python 3 标准库。第二条命令使用 MATLAB R2024b 与 Python NumPy，在新的工作目录中复算 113 份 CSV，无需运行 GPU 求解器。

```powershell
python -B .\verify_v0.py
python -B .\verify_v0.py --replay
```

归档保留分析所需的六路双精度信号。另四份历史探针与坐标对照表已随包附上，重新生成它们需要原工程的完整探针。新仿真会输出全部通道。请保留三个阶段的相对目录结构。

## 时窗实验

下图使用 2.112 至 109.824 GHz 之间的 52 个共同原生频点。40 万步记录的原生频率间隔为 528 MHz。补零至 50 MHz 取样间隔只用于查看有限时窗内的频谱细节。

![三个时窗下的幅度和相位均方根误差](SlabFDTD_v0/26_Windows/05_Results/Z02_400k/analysis/rmse.png)
