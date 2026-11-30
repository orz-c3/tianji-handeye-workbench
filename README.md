# 天机 M6 主动手眼标定工作台

在 DAX 底座上的 Marvin 696 或 809 左臂上模拟腕部相机拍摄 ChArUco 标定板。你可以让算法逐拍选择视点，求相机相对手腕的安装位姿，也可以让几种算法在同一轮里比较，再从图像和曲线查看各自拍到了什么、从第几拍开始得到稳定的解。

**[下载 Windows x64 免安装工作台（ZIP）](https://github.com/orz-c3/tianji-handeye-workbench/releases/latest/download/Tianji-HandEye-Workbench-Windows-x64.zip)** · [版本与校验值](https://github.com/orz-c3/tianji-handeye-workbench/releases/latest) · [历史开发记录与数据下载索引](archive/README.md)

## 第一次运行

1. 将 ZIP **全部解压**到可写目录，双击 **启动手眼标定.cmd**。包内已带 Python、图形界面、计算库和两个机械臂模型。快速针孔仿真可以离线运行。
2. 在 **机械臂型号** 选择 **696**，**采图方式** 选择 **快速针孔仿真**，**主方法** 选择 **CRV＋退火＋在线质量评估**。第一次运行让 **副方法** 保持 **无**，保留默认的 **36 个标定视点、12 个验证视点**。
3. 点击 **运行实验**。每拍记录手腕位姿、腕部相机图像和角点检测结果。检测失败也会用掉一拍。验证视点单独留出，用于检验各拍得到的外参。
4. 完成后进入 **采图记录与逐步精度**。点选一拍查看当时的图像和姿态。点击 **打开实验报告** 查看每项误差最低的拍次，或点 **打开结果目录** 取出本轮数据。

下图是 696 的针孔仿真。把 **固定板平面标定（RGB-D）** 加为副方法，就能像图中一样逐拍对照两条采集序列。

![工作台对照回放在线 CRV 与固定板平面法，两行分别显示腕部图像、机器人姿态和逐拍误差](docs/workbench.png)

## 按相机和实验问题选择算法

| 你想做什么 | 在工作台中选择 | 算法怎样使用观测 |
| --- | --- | --- |
| 只有 RGB，标定板固定，板在基座中的位置未知 | **CRV＋退火＋在线质量评估** | 从 ChArUco 角点求每拍的板位姿，结合手腕运动求手眼外参，再联合优化外参和板位姿。依据预计信息增益选择下一视点，并用退火细调关节角。 |
| 有与 RGB 配准、同步的轴向深度，板的位置未知 | **固定板平面标定（RGB-D）** | 每个视点停稳后采多帧深度，拟合板面。用多个视点的平面和手腕位姿一起求手眼外参、公共深度倍率及基座系下的板平面。默认每点 5 帧深度。 |
| 想在已知板心基座坐标的条件下比较固定顺序和主动选点 | **CVG25（固定网格 RGB-D）**、**信息增益 NBV + CVG25（RGB-D）** | 两者使用同一网格和 RGB-D 求解器。前者按预定顺序采图，后者取得初值后按预期信息增益选择下一点。 |
| 想研究视点朝向，或隔离 DVQF 选点评分的影响 | **DVQF（板系多朝向）**、**DVQF 评分 + CVG25（固定网格）** | 前者在板坐标系中生成多朝向候选，用历史观测预测候选腕部位姿；后者把 DVQF 的选点评分用于固定网格，保留 CVG25 求解器。 |
| 想衡量质量评分或退火各自的贡献 | **CRV＋质量评分（消融）**、**CRV＋退火（消融）**、**CRV＋质量评分＋退火（最终）** | 三种配置共用多朝向基础候选和多角点求解器。带固定质量评分的配置使用随包提供的模型。 |
| 想验证自己的选点策略 | **我的选点策略 + Park–Martin** | 用同一图像检测与求解流程，和随机、位姿多样性、信息增益基线对照。 |

### 让在线 CRV 从已有工况继续学习

第一次运行时，保持 **使用所选工况照片库，并追加本次采集** 未勾选。程序在 `datasets/quality_libraries/` 建库。它分别预测下一拍成功求出板位姿的概率 `p`，以及求解成功时预计可见角点的检出比例 `r`。每拍先检验拍前预测，再用实测结果更新。通过各自门槛后，对应预测才用于给候选视点打分。

同一机械臂、相机、镜头与采图工况下再次实验时，勾选上述选项并选中已有库。也可以先 **新建空库 → 导入旧采集…**，选择一轮在线采集或一个配对实验目录。程序将标定照片按批次入库，验证照片留在本轮结果中。[在线门槛（696）](handeye/online_quality_default_696.json) · [在线门槛（809）](handeye/online_quality_default.json)

### 做一次可复现的配对比较

将在线 CRV 设为主方法、固定板平面法设为副方法，保持相同的型号、采图方式和预算。两种方法各自选择标定视点，同轮共享验证视点。要保存种子和参数，在便携包的解压目录打开 PowerShell，运行同一实验：

```powershell
.\runtime\python.exe -m handeye.paired_experiment --robot-version 696 --backend pinhole --methods crv_board_pose_online_quality_anneal depth_plane --budget 36 --validation-budget 12 --validation-depth-frames 5 --seeds 7
```

在 **采图记录与逐步精度** 用 **一起播放** 对齐拍次，或进入 **精度曲线总览** 查看整轮变化。

| 指标 | 如何阅读 |
| --- | --- |
| 留出 RGB 重投影 RMSE（px） | 把板角点投影到独立验证图像，统计预测与实测像素的偏差。可用来检查外参能否解释新视点。 |
| 仿真真值平移误差（mm） | 估计与仿真设定的相机安装位置之间的距离。 |
| 仿真真值旋转误差（°） | 估计与仿真设定的相机安装朝向之间的夹角。 |

结果默认保存在 `results/tianji/paired/<本次实验>/`。顶层 `实验报告.html` 可离线打开，`run_config.json` 记录型号、方法、种子和预算。各方法子目录的 `summary.json` 保存最终估计。`T_gripper_camera` 将相机光学坐标系中的点变换到左手腕 TCP 坐标系，平移单位为米。固定板平面法的 `calibration.json` 还保存 `depth_scale`。同一次实验的三项误差可能在不同拍次达到最低值。

### 替换自己的选点策略

在主方法中选择 **我的选点策略 + Park–Martin**，点击 **定位我的策略文件**。编辑解压目录中的 `my_policy.py`，保留入口 `select_next(state, rng)`。例如可以先按候选编号从小到大采集：

```python
def select_next(state, rng):
    return min(view.id for view in state.candidates)
```

保存后，将 **信息增益 NBV + Park–Martin** 设为副方法，再点 **运行实验**。策略收到已采观测、剩余候选的关节角和 TCP 位姿、当前外参和板位姿估计，以及剩余预算。每次返回一个当前候选的整数 ID。随包的初始策略调用信息增益基线。[策略入口](my_policy.py) · [输入字段和内置基线](handeye/policies.py)

## Isaac 实时采图与回放

- **Isaac 实时采图（每次重新拍摄）** 使用另行安装的 Isaac Sim 6.2。默认目录为 `D:\Isaac\Sim`。其他位置可在 PowerShell 中设置 `$env:ISAAC_SIM_PATH = 'E:\Isaac\Sim'` 后，从同一窗口运行 `.\启动手眼标定.cmd`。点击 **查看 Isaac 场景** 可打开当前型号的场景。
- **回放已保存图库** 用已有采集重新运行实验。选择采集时的机械臂型号，点 **选择回放图库** 指定与方法、标定预算、验证视点匹配的图库。较早的天机图库使用 809。若只想逐拍查看一次已完成的实验，点 **查看历史实验…**，选择含 `comparison.json` 或 `summary.json` 的结果目录。

## 从源码运行

使用带 Tk 的 Python 3.12，在仓库根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m handeye.gui
```

Windows 构建流水线、测试结果和发布记录可在 GitHub Actions 查看。历次算法迭代、旧版首页、复现实验脚本、报告与原始采集的下载和恢复方法汇总在归档索引。[构建流水线](https://github.com/orz-c3/tianji-handeye-workbench/actions) · [历史开发记录索引](archive/README.md)
