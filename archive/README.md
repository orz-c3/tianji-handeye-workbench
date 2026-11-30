# 历史开发记录与下载索引

阅读开发过程和实验报告，下载 **development-records.zip**，解压后打开其中的 `README.md` 或下表列出的报告。查看某个实验的逐拍原图或回放数据，先下载 **catalog.zip**，按目录筛选所需分卷。[历史归档发行页](https://github.com/orz-c3/tianji-handeye-workbench/releases/tag/history-2026.11.30)

## 选择下载内容

| 下载 | 内容与打开方式 |
| --- | --- |
| [development-records.zip](https://github.com/orz-c3/tianji-handeye-workbench/releases/download/history-2026.11.30/development-records.zip) | 改版前工作树的源码、旧首页、算法研究接力、模型原始包与演示视频，以及实验报告、图表和复现实验脚本。保留原始目录，可直接解压阅读。 |
| [records.zip](https://github.com/orz-c3/tianji-handeye-workbench/releases/download/history-2026.11.30/records.zip) | 实验配置、逐拍测量、在线模型样本、结果、CSV、日志和图库清单。与开发记录包解压至同一个历史目录即可按原路径阅读。 |
| [catalog.zip](https://github.com/orz-c3/tianji-handeye-workbench/releases/download/history-2026.11.30/catalog.zip) | 包含可搜索的 `files.tsv`、恢复脚本 `restore.py`。每条记录写明原路径、字节数、SHA-256、所在 ZIP 和 ZIP 内路径。 |
| [frames 分卷](https://github.com/orz-c3/tianji-handeye-workbench/releases/expanded_assets/history-2026.11.30) | 标定、验证、回放和质量照片库中的原始 PNG 帧与 NPY 深度。相同内容只保存一份，恢复脚本会将它写回所选目录的全部原始位置。 |
| [git-history.zip](https://github.com/orz-c3/tianji-handeye-workbench/releases/download/history-2026.11.30/git-history.zip) | 含完整 Git bundle。解压后运行 `git clone -b main history.bundle historical-workbench` 查看改版前的 19 个提交和本地 DVQF 开发分支。 |
| [SHA256SUMS.txt](https://github.com/orz-c3/tianji-handeye-workbench/releases/download/history-2026.11.30/SHA256SUMS.txt) | 各个 ZIP 的 SHA-256。可用 `Get-FileHash 文件名 -Algorithm SHA256` 核对。 |

## 从哪份报告读起

| 主题 | development-records.zip 内的入口 |
| --- | --- |
| 算法决策与实验沿革 | `算法研究接力.md`、`README.md` |
| CRV、CVG25 和 DVQF 如何选择视点 | `benchmarks/tianji/crv2023_ablation/实验报告.md`、`benchmarks/tianji/cvg25_nbv48_trial/实验报告.md`、`benchmarks/tianji/dvqf_comparison/实验报告.md` |
| 标定板入镜、跨工况泛化与图像质量 | `benchmarks/tianji/crv_board_visibility/实验报告.md`、`benchmarks/tianji/crv_generalization/实验报告.md`、`benchmarks/tianji/marker_quality_stress/实验报告.md` |
| 696 与 809 的工作空间和质量门限 | `benchmarks/tianji/arm_reach_comparison/准确度对比.md`、`benchmarks/tianji/threshold_study_696/复测报告.md` |
| 采图节奏、36＋12 留出验证与 RGB 选拍 | `benchmarks/tianji/cadence_study/补测报告.md`、`benchmarks/tianji/validation_selection_36_12/评估报告.md`、`results/tianji/rgb_only_consistency/结果.md` |

## 按目录恢复原始实验

1. 新建一个下载目录，放入 `catalog.zip`，将其中的 `restore.py` 解压到同一目录。
2. 在这个目录打开 PowerShell，用 Python 3.11 或更新版本查询所需 ZIP。将示例目录换成 `files.tsv` 里的任意文件或目录路径。

   ```powershell
   python restore.py --prefix datasets/isaac
   ```

3. 在历史归档发行页下载列出的 ZIP，放入同一目录，保留原文件名。运行下列命令恢复到新目录。脚本会按索引逐文件核对 SHA-256。

   ```powershell
   python restore.py --prefix datasets/isaac --output .\historical
   ```

4. 查看其他实验，可把前缀换成 `results/tianji/cadence_study` 等路径。省略 `--prefix` 可列出或恢复整套快照。工作台回放时，选择恢复出的相应图库及其采集时的机械臂型号。

快照覆盖 2026-11-30 归档时的项目文件、脚本和本地实验记录。排除了 Python 字节码、OptiX 运行缓存及生成视频时下载的 FFmpeg 工具依赖。早期 v0.1.0 还保留原始发行的八个 ZIP，其中的 809 图库可直接解压回放。[v0.1.0 原始发行及八个实验数据包](https://github.com/orz-c3/tianji-handeye-workbench/releases/tag/v0.1.0)
