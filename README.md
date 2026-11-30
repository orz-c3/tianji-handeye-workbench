# 天机 M6 主动手眼标定实验台

**「CRV＋退火＋在线质量评估」** 用天机 M6 的左腕相机拍摄固定 ChArUco 标定板，估计相机相对手腕的安装位姿。每轮从零开始，先用 CRV 的预期信息增益和模拟退火决定下一拍的位置与朝向。算法用本轮已经拍回的图像训练质量模型，预测足够准时自动将它用于选点。首次运行无需准备历史照片。

## 运行一次实验

在 Windows 安装带 Tk 的 Python 3.10 或更新版本。在仓库根目录打开 PowerShell，安装依赖并启动实验台。以后可以直接双击仓库内的 **启动手眼标定.cmd**。

```powershell
python -m pip install -r requirements.txt
python -m handeye.gui
```

控制台的 **机械臂型号** 默认选中 **696**，也可以切回 **809**。两个型号都装在同一 DAX X7-EDU 底座上。切换后可在 **机器人预览** 中查看整机，或点 **查看 Isaac 场景**。实验按选中的型号计算关节位姿并采图。回放已有图库时，选择采集该图库的型号；本次加入 696 前保存的天机图库使用 809。命令行运行实验可用 `--robot-version 696` 或 `--robot-version 809`。

1. 将 **主方法** 选为 **「CRV＋退火＋在线质量评估」**。单独运行时将 **副方法** 选为 **「无」**。要看在线评估带来的差异，将副方法选为 **「CRV＋退火（消融）」**。第三、第四方法保持「无」。
2. **采图方式** 选 **「Isaac 实时采图（每次重新拍摄）」**。此模式使用 Isaac Sim 6.2，默认安装目录为 `D:\Isaac\Sim`，其他位置可通过 `ISAAC_SIM_PATH` 指定。只装了普通 Python 时，选 **「快速针孔仿真」** 即可试跑。
3. **视点预算** 保留 **48**，点 **「运行实验」**。每种方法各有 48 次拍摄机会，检测失败也占一拍。新实验默认每累计 4 个可评分样本检查一次启用条件。「拍后质量告警」是供操作者查看异常原图的独立选项，可以保持关闭。
4. 运行结束后，在 **「采图记录与逐步精度」** 逐拍对照两种方法的图像、手腕姿态与误差。点 **「打开实验报告」** 查看汇总。每次实验存入 `results/tianji/paired/` 下的独立目录，各方法的 `curve.csv` 保存逐拍误差，在线方法的 `online_quality.jsonl` 保存拍前预测、实测值和启用拍次。

同一组 48 拍对照也可从命令行启动。将 `isaac-live` 改为 `pinhole` 即可运行针孔仿真。

```powershell
python -m handeye.paired_experiment --robot-version 696 --backend isaac-live --methods crv_board_pose_online_quality_anneal crv_board_pose_anneal --budget 48 --seeds 7
```

## 在线质量评估怎样影响下一拍

`p` 预测从候选视角拍摄时 PnP 成功求出标定板位姿的概率，`r` 预测 PnP 成功时能检出多少比例的预计可见角点。模型开始预测后，每次拍摄前保存模型预测和本轮此前观测的均值。拍后先比较两种预测的平方误差，再用实测结果更新系数。模型成熟度直接用已选视点的照片评估，无需为其他候选额外采图。

控制台按机械臂型号读取默认门槛。696 和 809 当前均在 `p`、`r` 各自的第 4、8、12……个可评分样本后检查是否启用。与用此前均值预测相比，累计平均平方误差降幅须 **大于 0.005**，最近 4 个样本的平均降幅也须为正，且样本要覆盖两档标记投影尺寸。`p` 还需至少有两次 PnP 成功和两次失败，`r` 只在成功且能计算角点比例时记分。满足条件的项从下一拍起修正候选得分。回放采用图库中记录的规则。[696 默认门槛](handeye/online_quality_default_696.json) · [809 默认门槛](handeye/online_quality_default.json) · [在线模型](experiments/board_factorial/online_quality.py) · [候选评分与退火](experiments/board_factorial/policy.py)

## 在线质量评估的开发历史

早期的「CRV＋质量评分＋退火（最终）」使用独立历史图库拟合的固定系数。为支持从第一张照片开始采集，在线版本改用本轮观测训练。开发阶段在原台架、移板、重装相机并降低照明三个 Isaac 工况上运行 18 条「CRV＋退火」主线，扩展首次检查样本数和误差领先幅度后，共闭环比较 42 套 `p`、`r` 门槛组合，按开发结果选定目前的默认值。[开发轮补测报告](benchmarks/tianji/threshold_study/supplement/r_at_selected_start/补测报告.md) · [冻结配置](benchmarks/tianji/threshold_study/supplement/r_at_selected_start/validation_rules.json)

阶段五换用 12 个新种子，在三个工况上得到 36 对独立验证结果，每轮 48 拍。按平移误差 ≤ 0.05 mm 且旋转误差 ≤ 0.01° 计，两组均有 36/36 轮曾达标。基线和在线方法平均分别在第 9.25、7.89 拍首次达标，配对差为 −1.36 拍，95% 区间为 [−3.20, +0.48] 拍，仍包含零。第 48 拍达标轮数分别为 33/36、36/36。实验台通用报告使用 0.5 mm、0.05° 的达标标准，两套精度标准均用于事后统计，采集按设定拍数完成。[逐轮验证结果](benchmarks/tianji/threshold_study/supplement/r_at_selected_start/validation.json) · [各阶段记录](benchmarks/tianji/threshold_study/阶段记录.md)

## 更多实验与实现资料

<details>
<summary>实验台演示录像</summary>

[![测试 1 录像预览，三种方法并排显示腕部相机图像、机器人位姿和逐拍误差曲线](docs/media/test-1-preview.jpg)](docs/media/test-1.mp4)

[观看《测试 1》完整录像（2 分 42 秒）](docs/media/test-1.mp4)。约在 0:55 进入三种方法的结果回放，可对照同一拍的标定板图像、手腕位姿和精度变化。

</details>

<details>
<summary>早期 CRV 固定质量模型、整板入镜与消融实验</summary>

<a name="crv-最终算法与两个消融实验"></a>

### 固定质量模型与两个消融实验

实验台的 **CRV** 使用多角点估计板位姿，并在可同时平移和转动的手腕姿态中选择下一拍。**CRV＋质量评分＋退火（最终）** 在此基础上同时启用质量评分和模拟退火，默认关闭整板入镜硬限制。相机可以靠近板边取景。每张有效图像至少提供六个非共线的 ChArUco 角点，由 PnP 估计整块板相对相机的位置和朝向。机器人在初始化时优先绕两个独立方向转动，Park–Martin 用这些相对运动求出手眼外参初值，再用历帧实测角点的重投影误差联合优化相机安装外参和固定板的基座位姿。[板位姿与手眼外参求解](handeye/crv_board_pose.py)

三个变体共用每轮 192 个包含平移和转动的离散基础候选。基础评分衡量新增可见角点预计能给手眼外参增加多少信息。质量模型用独立历史图像拟合，预测该视点的 PnP 成功概率和成功时可检出的角点比例，据此调整候选得分。模拟退火从当拍得分最高的离散候选出发，对七个关节角做 32 次连续扰动，执行搜索中得分最高的可行姿态。[候选池](experiments/board_factorial/pool.py) · [评分与退火](experiments/board_factorial/policy.py) · [冻结的质量模型](experiments/board_factorial/quality_model.json)

| 实验台名称 | 方法 ID | 质量评分 | 模拟退火 | 48 拍平均平移误差（mm） |
| --- | --- | :---: | :---: | ---: |
| **CRV＋质量评分＋退火（最终）** | `crv_board_pose_quality_anneal` | 开 | 开 | 0.02246 |
| CRV＋质量评分（消融） | `crv_board_pose_quality` | 开 | 关 | 0.01928 |
| CRV＋退火（消融） | `crv_board_pose_anneal` | 关 | 开 | 0.03023 |

表中数值来自原台架八个配对种子，整板硬限制关闭。在这一批数据里，仅质量评分组的平均平移误差最低。下一节给出独立种子、不同场景和更短预算下的复测结果。[八种子消融结果](benchmarks/tianji/board_factorial/实验报告.md)

在实验台选择「Isaac 实时采图」，可以并列运行上述三个方法。以下命令运行三组对比，每组尝试 24 拍。检测失败占一拍，每轮另留六个独立视点用于评估。

```powershell
python -m handeye.paired_experiment --backend isaac-live --methods crv_board_pose_quality_anneal crv_board_pose_quality crv_board_pose_anneal --budget 24 --seeds 7
```

实验台的基础方法 **CRV**（`crv_board_pose`）使用 48 个离散多朝向候选。要在相同的 192 个候选上衡量质量评分和退火各自的贡献，可查看四策略配对实验，其中包括同时关闭两项的基线。[基础 CRV 的十轮回放](benchmarks/tianji/crv_board_pose/实验报告.md) · [192 候选四策略对照](benchmarks/tianji/board_factorial/实验报告.md)

## 整板入镜硬限制有必要吗？

以腕部相机能否拍到印刷棋盘的四个外角判定整板入镜。开启硬限制时，初始化预留视野余量，取得初值后要求四个外角的预测边距均至少为 8 px，离散候选与连续退火提议都须通过。关闭时允许板边裁切。各轮按相同种子和拍数配对，主要比较手眼外参平移误差，并用拍后数据核对实际入镜情况。

1. **先在单板心、固定朝向流程上提出假设。** 首批四个种子里，开启限制后，两个不带退火的方法在第 48 拍的平均平移误差下降，两个带退火的方法上升。换八个新种子后，质量＋退火组的平均变化仅为 +0.00009 mm。两个退火组相对两个无退火组的变化差，在八个种子中四正四负。[四轮视野审计](benchmarks/tianji/crv_board_visibility/实验报告.md) · [八轮独立复测](benchmarks/tianji/crv_full_board_replication/实验报告.md)
2. **检验多角点板位姿是否改变结论。** 在同八个种子上交叉比较两种标定流程、四种策略和整板开关，每条轨迹 48 拍。共 128 条轨迹、6,144 次尝试，其中单板心的 64 条沿用上一步记录。多角点流程中，开启限制使整板入镜从 317/1,536 升至 1,536/1,536，可求板位姿的帧数却从 1,319 降至 1,247。四种策略等权平均，第 48 拍平移误差增加 0.00919 mm。单板心流程增加 0.00254 mm，两种流程的差为 +0.00665 mm，95% 配对区间为 [−0.00820, +0.02150] mm。[四策略结果与逐图复核](benchmarks/tianji/board_factorial/实验报告.md)
3. **换场景、换种子、换拍数。** 取上一轮表现靠前的仅质量评分和质量＋退火，在原台架、移板、重装相机并降低照明三个 Isaac 场景分别使用 12 个新种子，每种策略交叉整板开关，共 144 条轨迹。下表是 36 个场景与种子组合的平均平移误差。12 和 24 拍取自同一条 48 拍轨迹在该拍已有的观测，每种组合等权。[跨场景实验报告](benchmarks/tianji/crv_generalization/实验报告.md) · [逐场景数据及配对区间](benchmarks/tianji/crv_generalization/comparison.json)

| 多角点＋多朝向策略 | 整板硬限制 | 12 拍（mm） | 24 拍（mm） | 48 拍（mm） |
| --- | :---: | ---: | ---: | ---: |
| **质量评分＋模拟退火** | **关** | **0.03334** | **0.02385** | **0.02122** |
| 质量评分＋模拟退火 | 开 | 0.03760 | 0.03258 | 0.02750 |
| 仅质量评分 | 关 | 0.03527 | 0.02779 | 0.02359 |
| 仅质量评分 | 开 | 0.04086 | 0.03517 | 0.02894 |

在这三个仿真场景里，整板限制开启后 3,456 次尝试全部整板入镜，两种策略在三个预算下的平均平移误差均上升，因此最终配置允许板边裁切。以平移 ≤ 0.05 mm 且旋转 ≤ 0.01° 为示例目标，最终算法在 12、24、48 拍分别有 31/36、36/36、36/36 组达标。三个预算下最终配置的平均平移误差均最低，但固定整板开关比较“有退火与无退火”时，六项配对差的 95% 区间均跨零，个别场景的排序也会改变。[各预算达标数与独立复核](benchmarks/tianji/crv_generalization/实验报告.md)

在已配置 Isaac Sim 的机器上，用第一条命令可从新的输出目录重新采集三场景数据。第二条命令复算两种流程的八种子配对实验，需先准备该实验引用的单板心采集记录及共同留出图。[八种子配对实验设计](benchmarks/tianji/board_factorial/实验报告.md)

```powershell
D:\Isaac\Sim\python.bat -m experiments.board_factorial.generalization --output results/tianji/crv_generalization/reproduce
D:\Isaac\Sim\python.bat -m experiments.board_factorial.run --output results/tianji/board_factorial/reproduce
```

## 历史单板心实验记录

早期实验把固定手腕朝向、观测板心 RGB-D 并估计深度倍率的四个方法记为 `crv2023`、`crv2023_quality`、`crv2023_anneal` 和 `crv2023_quality_anneal`。这四个方法已从实验台和运行入口移除。旧报告保留当时的名称、逐轮精度和入镜审计。复现旧实验时使用提交 `b09c174` 的代码与对应图库。[历史版本](https://github.com/orz-c3/tianji-handeye-workbench/tree/b09c174ebe8ce6e34dddbc4457d2db76377f45b1) · [历史四组配对结果](benchmarks/tianji/crv2023_ablation/实验报告.md)

</details>

<details>
<summary>DVQF、CVG25 和历史单板心方法的对比实验</summary>

### DVQF 与 CVG25 对比怎么跑

在桌面实验台保留默认的「CVG25（固定网格 RGB-D）」和「信息增益 NBV + CVG25（RGB-D）」，在「第三方法」中选择要对比的 DVQF 模式。

| 实验问题 | 第三栏选项 | 采图与评分 |
| --- | --- | --- |
| 让 DVQF 自己决定相机从哪里、以什么朝向看板，整套标定效果如何？ | **DVQF（板系多朝向）** · `dvqf` | 选「Isaac 实时采图」。每个候选都在标定板坐标系中定义。各历史帧分别预测到达该候选所需的手腕位姿，按预测的分散度和近邻惩罚评分，再执行得分最高的可达候选的平均手腕位姿。三种方法共用本轮的独立测试图。 |
| 给三种方法相同的图像和 CVG25 求解器，哪种选点顺序更快达到目标精度？ | **DVQF 评分 + CVG25（固定网格）** · `cvg25_dvqf` | 三组共用初始化和 48 个固定朝向的网格点。取得初值后分别按固定顺序、信息增益和 DVQF 评分选择下一点。使用已有完整 48 点 RGB-D 图库可直接回放。 |

下面两条命令分别运行上述两组对比，每种方法 48 拍。第一条用 Isaac 重新采图。第二条读取本机已有的网格图库，也可在命令末尾加 `--captures` 并指定图库目录。回放完整 DVQF 时，需使用保存了该方法实际手腕指令和对应 RGB-D 图像的采集记录。[板系候选、评分与手眼求解](handeye/dvqf.py) · [固定网格评分](handeye/dvqf_grid.py)

```powershell
python -m handeye.paired_experiment --backend isaac-live --methods cvg25_grid cvg25_nbv dvqf --budget 48
python -m handeye.paired_experiment --robot-version 809 --backend replay --methods cvg25_grid cvg25_nbv cvg25_dvqf --budget 48
```

## 历史单板心方法与两条 CVG25 基线的实验结果

这项历史对照中的三种方法都使用 CVG25 求解器。其中的单板心方法根据希望板心出现在画面中的位置和深度生成固定朝向的候选位姿，再用七维信息增益选点。

**三轮 Isaac Sim 对比，每种方法每轮 48 拍。** 三轮使用种子 7、19、42，同轮共用独立测试图。表中误差为三轮均值。“持续达标”指从该拍起直到第 48 拍，平移误差始终 ≤ 0.5 mm 且旋转误差始终 ≤ 0.05°。检测失败也占一拍。

| 方法 | 第 8 拍平移误差 | 第 48 拍平移误差 | 第 48 拍旋转误差 | 第 48 拍留出重投影 RMSE | 持续达标拍数（中位数） | 有效训练帧 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CVG25 固定网格 | 0.698 mm | 0.174 mm | 0.0215° | 0.155 px | 28 | 130/144 |
| 信息增益 NBV + CVG25 | 0.308 mm | 0.174 mm | 0.0215° | 0.155 px | 6 | 130/144 |
| **历史单板心方法** | **0.103 mm** | **0.067 mm** | **0.0081°** | **0.152 px** | **5** | **109/144** |

![三轮 Isaac Sim 实验中三种方法随累计拍数变化的平移误差、旋转误差和留出重投影 RMSE](benchmarks/tianji/crv2023_trial/48点精度曲线.png)

另一次历史复测使用种子 7，单板心方法的第 48 拍结果为 **0.082 mm、0.008°、0.143 px**（平移、旋转、留出重投影 RMSE），两条网格基线均为 **0.196 mm、0.025°、0.163 px**。[逐轮结果与历史版本复现命令](benchmarks/tianji/crv2023_trial/实验报告.md)

</details>

<details>
<summary>其他实验台功能、回放与结果文件</summary>

### 运行默认的 CVG25 对照

双击桌面的 **天机手眼标定实验台**，或双击本目录的 **启动手眼标定.cmd**。默认主方法是固定网格 CVG25，副方法是 NBV + CVG25，采图方式是 Isaac 实时采图。点一次 **运行实验**，两种方法就在同一组观测上各完成一次实验。只跑一种方法时，副方法选 **无（仅运行主方法）**。

要同时比较两种默认方法与多角点方法，可在第三个方法下拉框选择 **CRV**。三组共用每轮的独立测试图，训练图按各方法选择的手腕位姿采集。

**视点预算** 可填 1–48，默认 48，表示每种方法可尝试的拍摄次数。检测失败也占一拍，6 个独立测试视点另计。预算小到无法标定时，报告仍保存已采记录，误差字段留空。

**拍后质量告警** 默认关闭。在「视点预算」旁勾选后再运行，实验台会检查每拍腕部图像中 ArUco 码块的黑白对比度和边缘清晰度。出现异常时可点「查看此拍原图」，检查是否失焦、拖影或缺墨。无法求出板位姿或缺少可评分码块时显示「无法评估」。实验继续选点和标定，是否重拍由操作者决定。实验结束后，在「采图记录与逐步精度」的「拍后检查」列选择一拍，可看原图和具体原因。命令行运行配对实验时加 `--quality-alarm` 可启用同一选项。[告警规则与验证结果](benchmarks/tianji/marker_quality_stress/实验报告.md)

## 算法动态对比图

**两种方法第一次分叉，是在得到同一份初始标定结果后，决定“下一张去哪拍”的那一步。** 左边的 CVG25 取预排网格中的下一点。右边的 NBV + CVG25 用当前手眼外参和深度倍率预测剩余位置的信息增益，选得分最高的一点。选定位置后，两组都采集 RGB-D、检测板心、更新外参，然后各自决定下一拍。

![48 拍双方法动态对比：共同初始化，固定组按序取点，NBV 组预测观测并按联合熵降选点，两组汇合到同一个标定求解器](Tianji/cvg25-components.gif)

可以直接在下表点开组件，查看它接收什么、输出什么，以及下一步交给谁。想在图上点击节点并沿关联组件跳转，下载 HTML 后用浏览器打开。[下载完整交互图](https://github.com/orz-c3/tianji-handeye-workbench/raw/refs/heads/main/Tianji/cvg25-components.html)

<details>
<summary>共同起点 · 第一次选点前，两组已经知道什么？</summary>

两组共用 48 个固定腕部朝向的网格位置、相机内参和已知板心基座坐标。先按相同顺序采集板心像素、轴向深度和同步 TCP 位姿。积累至少三组有效且不共线的三维点对后，CVG25 求出同一份初始手眼外参 X 和深度倍率 s。两组选点策略从这里分开。

</details>

<table>
<thead><tr><th>CVG25 固定网格</th><th>信息增益 NBV + CVG25</th></tr></thead>
<tbody><tr>
<td valign="top">
<details><summary>取顺序下一点</summary><p>输入是预排的网格编号和已尝试的位置。读出下一个编号，交给采图模块。上一拍检测是否成功都按这个顺序往下走。</p></details>
</td>
<td valign="top">
<details><summary>预测板心观测</summary><p>输入是当前 X、s、候选 TCP 位姿、已知板心和内参。输出各候选的预计板心像素、原始轴向深度和可见性，交给信息矩阵计算。</p></details>
<details><summary>估计不确定性</summary><p>用已采有效观测、预测观测和噪声权重，计算当前信息矩阵，以及每个候选预计增加的信息。七个维度对应六维手眼外参和一维对数深度倍率。</p></details>
<details><summary>计算联合熵降</summary><p>比较加入每个候选前后的信息矩阵，得到该位置的预期信息增益。分数交给下一步选点，同时记入日志，供采集结束后检验。</p></details>
<details><summary>取最高分点</summary><p>从剩余可评分的位置取信息增益最大的编号，交给与固定组相同的采图模块。所有剩余候选都无法评分时，按编号继续尝试。</p></details>
</td>
</tr></tbody>
</table>

<details>
<summary>重新汇合 · 两组拿到视点编号后做什么？</summary>

采集该视点的 RGB-D 和同步 TCP 位姿，从图像中检测 ChArUco 板心角点 ID 17，读取它的深度，构造相机系和 TCP 系的三维点对。CVG25 用全部有效点对更新外参和深度倍率，固定组继续读预排列，NBV 组用更新后的估计给剩余位置重新评分。检测失败消耗一拍，沿用已有估计。[共同的求解代码](handeye/cvg25.py)

</details>

<details>
<summary>48 拍结束 · 怎么检查“预期有用”与“实际精度提升”是否一致？</summary>

每轮在相同观测上按拍次对齐，比较平移误差、旋转误差、独立留出图的重投影 RMSE 和首次达标所需拍数。还可以固定同一拍之前的标定状态，把候选的预测增益排名与加入该候选后实际的留出误差降幅排名比较。[正式实验与增益检验](benchmarks/tianji/cvg25_nbv48_trial/实验报告.md)

</details>

## 从 GitHub 启动

继续设计算法时，可先读[算法研究接力](算法研究接力.md)，其中整理了正式对比的实验记录、代码入口和待验证的问题。

在 Windows 安装带 Tk 的 Python 3.10 或更新版本，在仓库根目录运行以下命令启动实验台。

```powershell
python -m pip install -r requirements.txt
python -m handeye.gui
```

要回放一套已保存的 48 点图库，在实验台选择 **回放已保存图库**。命令行也可以自动选择一套图库。回放 v0.1.0 发布的图库时，将机械臂型号选为 **809**。首次使用时下载 `benchmarks-01.zip` 和 `benchmarks-02.zip`，解压到仓库根目录。[v0.1.0 实验数据](https://github.com/orz-c3/tianji-handeye-workbench/releases/tag/v0.1.0)

```powershell
python -m handeye.paired_experiment --robot-version 809 --backend replay --methods cvg25_grid cvg25_nbv --budget 48
```

要生成新观测，在界面选择 **Isaac 实时采图** 或 **快速针孔仿真**。实时采图使用 Isaac Sim 6.2，Windows 默认位置为 `D:\Isaac\Sim`，可通过 `ISAAC_SIM_PATH` 指定其他安装位置。针孔模式使用本地 Python 生成模拟观测，两种模式都可以直接从源码启动。

- [桌面界面](handeye/gui.py) 和 [逐拍回放](handeye/playback.py)
- [CVG25 标定求解](handeye/cvg25.py)、[固定网格规划](handeye/cvg25_views.py) 和 [RGB-D 信息增益选点](handeye/cvg25_nbv.py)
- [Park–Martin 标定](handeye/vision.py)、[选点基线](handeye/policies.py) 和 [自定义策略入口](my_policy.py)
- [48 拍对比实验报告](benchmarks/tianji/cvg25_nbv48_trial/实验报告.md)

## 复现配对实验

- **重新采图。** 在默认的 48 拍双 CVG25 实验中，Isaac 按格点编号 `1000…1047` 各拍一次，供两种方法共用。每种方法按自己的决策逐张读取观测。固定组按编号取图，NBV 组先走相同的起始点，得到初始解后按信息增益选下一点。再次运行会重新渲染，RGB-D 观测可能有差异。
- **用原图重算。** 采图方式选 **回放已保存图库**，使用自动匹配的图库，或指定保存有 `manifest.json` 的单组图库目录。两种 CVG25 使用同一套网格图，包含 Park–Martin 的配置需要带可变手腕朝向和共同测试帧的图库。按实际选点保存的图库可复算原配置。在相同代码、运行环境和预算下回放同一套原图，两种 CVG25 各自的选点顺序和标定结果可以复现。
- **查每一拍实际输入了什么。** 打开该方法的 `decisions.jsonl`，逐行读取所选视点。历史 48 拍主实验曾打乱准备图库时的拍摄顺序，图库的 `manifest.json` 用 `capture_order` 记录了当时的拍摄顺序。算法在回放时始终按自己选中的编号取图。
- 运行后默认进入 **采图记录与逐步精度**。各方法按采集顺序分别列出成功与失败记录。点任一拍可定位相机图像和该步误差。每栏的 **播放 / 暂停** 单独控制。点 **一起播放** 可按相同拍次比较，点旁边的 **一起暂停** 可将各栏停在各自当前的拍次。播放键右侧的 **切换指标** 可依次查看本栏的平移误差（mm）、旋转误差（°）和留出重投影 RMSE（px）。顶部的 **统一切换指标** 可以同时切换各栏。**精度曲线总览** 显示整次运行的结果图。
- **打开实验报告** 提供所选一至四种方法的 HTML 报告。每次运行保存在 `results/tianji/paired/` 下独立的时间目录，包含 `实验报告.html`、按预算命名的精度图（如 `12点精度曲线.png`）、运行参数、每种方法的原图及逐拍数据。有相应增益记录时还会生成增益检验结果。

实验台与 Isaac 场景均使用 **DAX 机身 + 天机 M6 V4 双臂**的整机外观。底盘、三组全向轮、腰、躯干和头部包含 88 个来自 DAX 机身的外观部件。两种型号沿用同一底盘、双肩安装坐标、夹爪和相机安装位，实验腕相机固定在左侧 `TCP_Link_L`。

**696** 使用天机发布的左右臂原始运动学、限位、惯性、外观和碰撞几何。关节 3 相对上一级沿 Y 轴偏移 287 mm，809 的对应偏移为 400 mm。机身的 88 处外观位姿已与 DAX X7-EDU ROS 2 描述包的零位装配核对。当前肩部对位用于仿真，实物转接件孔位和尺寸尚未验证。[696 整机 URDF](Tianji/tianji_696.urdf) · [官方 M6_CCS 发布包](https://github.com/tianjizn/robot-assets/releases/download/Marvin_Dual-arm_URDF/M6_CCS.tar.gz)

**809** 使用原项目的运动学描述和整机外观，13 件原始机械臂 STL 已核实装配兼容性。左右上臂使用 Marvin 网格，将管段各加长 113 mm 以匹配 V4 的 400 mm 关节偏移。右腕外壳按局部 Z 轴旋转 180°，两个 Marvin 夹爪按法兰安装面固定，保留夹爪座和双指。机身按双肩中点对齐并保持水平，两套机身原肩距差 16.86 mm。上述部分为仿真外观适配；夹爪开度、腰、头和轮组在本实验中固定。碰撞和惯性沿用核实网格版本和天机描述，整机动力学与实物装配尺寸尚未验证。[13 件网格的来源和指纹](Tianji/meshes/sources.json)

## 看机器人和相机

- 在 **采图记录与逐步精度** 页，每种方法的标定板图像旁都有自己的机器人三维视图。点选记录或播放时，同一栏的图像、机械臂姿态和精度曲线跟随该方法的当前拍次更新。点 **一起播放** 可比较两种方法在同一拍选了什么位置。按住模型用鼠标左键拖动可环绕，滚轮可缩放。
- 用其他 URDF 查看器可打开 [696 整机模型](Tianji/tianji_696.urdf) 或 [809 整机模型](Tianji/tianji_full_appearance.urdf)。单独移动模型时，复制整个 `Tianji` 目录，保留 URDF 和网格的相对位置。`Tianji/tianji_verified_meshes.urdf` 另存了只装已核实部件的版本。
- 点 **查看 Isaac 场景** 即可打开选中型号的完整标定场景。也可以在 Isaac Sim 里直接打开 [696 场景](Tianji/HandEye_Lab_696.usdc) 或 [809 场景](Tianji/HandEye_Lab.usda)。自由视角为 **Perspective**，按住 **Alt + 鼠标左键** 拖动可环绕，中键拖动可平移，滚轮缩放。选中 Stage 中的机器人再按 **F** 可对焦。选择 **WristCamera** 可查看传感器视线。
- 标定台采用左腕相机和固定标定板。每次采图由程序把机械臂设置到目标关节角。底座和支架固定，右臂停放，场景中的机器人采用运动学定位。候选点检查关节范围、工作区和标定板可见范围，视点之间直接切换。研究对象是选点和标定精度，路径规划、接触动力学和电机控制需用相应实验另行验证。

</details>

<details>
<summary>添加选点方法、坐标约定、文献与训练接口</summary>

### 写自己的选点函数

编辑根目录中的 **my_policy.py**，入口为 `select_next(state, rng)`。返回 `state.candidates` 中某个视点的整数 `id`。在「实验方法」中选择「我的选点策略」后，运行时会使用保存后的代码。文件初始调用可运行的信息增益基线。

| 策略可读的输入 | 内容 |
| --- | --- |
| `state.observations` | 每个成功观测的关节角、同步TCP 位姿、角点 ID、三维板点、二维像素、PnP 板位姿、单帧重投影误差 |
| `state.candidates` | 剩余视点的 ID、7 个关节角和候选TCP 位姿 |
| `state.T_gripper_camera`、`state.T_base_board` | 基于已采帧的手眼和标定板位姿估计 |
| `state.remaining_budget`、`rng` | 剩余采图次数和可复现的随机数发生器 |

自定义选点策略使用 Park–Martin 求手眼初值，预留 6 个测试视点，从采集池获取至少 5 个有效初始观测。随后每次执行「策略选点 → 获取该视点图像与 TCP 位姿 → ChArUco 检测和 PnP → 更新外参」。选择随机选点策略时，程序用内部的随机数发生器从剩余候选中抽取下一点。一次检测失败也消耗一帧预算，并从候选池中移除该视点。回放模式只在选中某个视点后读取那一帧。

### 视点和坐标

所有矩阵采用 `T_A_B` 表示从 B 到 A 的变换，使用列向量、米和弧度。基座为 `Link_Base`，策略接口中的 gripper 表示左臂工具中心坐标系 `TCP_Link_L`，相机为 OpenCV 光学坐标系，x 向右、y 向下、z 向前。目标外参是 `X = T_gripper_camera`。固定板的基座位姿为 `Y = T_base_board`。每帧应满足 `T_base_gripper @ X @ T_camera_board ≈ Y`。

相机分辨率为 640 × 480，已知内参为 fx = fy = 575、cx = 319.5、cy = 239.5，采用无畸变相机。ChArUco 板有 8 × 6 个方格，方格边长 25 mm，标记边长 18 mm，字典为 DICT_4X4_50，原点在板面的左上角。Park–Martin 的每个有效视点需至少 6 个可用非共线角点，PnP 检查正深度、朝向和重投影误差。独立 CVG25 用实测中心角点和有效深度接受采图。两者共用独立留出视点的重投影评估。

### 选择实验方法

实验台可同时选择一至四种方法，按同一轮次、同一尝试拍数查看逐帧记录、精度曲线和报告。固定网格方法和可变朝向的 Park–Martin 方法使用各自的候选位置，共用同轮测试图。跨这两种标定流程比较时，误差同时受选点和求解器影响。

| 方法 | 怎样采图 | 怎样标定 |
| --- | --- | --- |
| 信息增益（NBV） | 初始采图后，根据当前估计给剩余视点打分，逐次选择下一张的位置 | RGB 角点估计板位姿，Park–Martin 结合多次 TCP 运动求解 |
| CVG25（固定网格 RGB-D） | 拍摄前确定笛卡尔网格与工具朝向，按预排顺序拍完全部位置 | 从中心像素和同步轴向深度恢复三维点，结合已知基座参考点及 TCP 位姿配准，估计外参和深度倍率 |
| 信息增益 NBV + CVG25（RGB-D） | 共用固定组的起始顺序，取得初始解后按 RGB-D 联合信息增益逐点决定下一张，在同一网格内拍完 | 与固定组共用 CVG25 的中心角点检测、Nelder–Mead 深度倍率搜索和 SVD 三维配准 |
| CRV | 在 48 个包含平移和转动的手腕姿态中，按可见角点的预期信息增益选择下一拍 | 多角点 PnP、Park–Martin 初值、联合重投影优化 |
| CRV＋退火＋在线质量评估 | 从 192 个基础候选和连续退火提议中选点，按本轮实拍结果更新 `p`、`r`，并按各自门槛启用 | 与基础 CRV 共用多角点板位姿求解和联合重投影优化 |
| CRV＋质量评分（消融）、CRV＋退火（消融）、CRV＋质量评分＋退火（最终） | 共用 192 个多朝向基础候选，按所选配置启用质量评分、退火或两者。三者默认关闭整板硬限制 | 与基础 CRV 共用多角点板位姿求解和联合重投影优化 |
| DVQF（板系多朝向） | 从指定起姿和绕腕部两轴的转动初始化。取得至少五帧有效观测后，从四层板系候选中评分选点，执行历史帧预测出的平均手腕位姿 | 同步 TCP 与每帧板位姿，双四元数求手眼初值，再最小化板上各角点在基座系中的跨帧偏差 |
| DVQF 评分 + CVG25（固定网格） | 同一初始化后，将剩余网格位姿转换到板系，用 DVQF 评分决定下一个网格编号 | 复用网格图、中心角点和 CVG25 求解器 |

<details>
<summary>CRV 的输入、选点和反馈</summary>

1. **拍摄和求解。** 每拍记录手腕位姿和图像中可见的 ChArUco 角点。用板上已知三维角点与实测像素求板相对相机的位姿，再结合多拍手腕运动求手眼初值。联合优化两组位姿时，残差来自实测角点的重投影误差。
2. **生成候选。** 每个候选包含机械臂关节角及对应的手腕位置和朝向。基础 CRV 使用 48 个候选，两个消融和最终版使用 192 个候选。初始选点优先取得平移基线和不同转轴的手腕运动。
3. **选择下一拍。** 取得外参和板位姿初值后，对各候选预测可见角点，按手眼外参的预期信息增益打分。质量模型修正候选得分，退火从最佳离散候选继续搜索连续姿态。执行选定的位姿，采图并更新估计。[基础 CRV](handeye/crv_board_pose.py) · [变体评分与退火](experiments/board_factorial/policy.py)

</details>

CVG25 针对天机工作空间设定 4 × 4 × 3 个格点，基座坐标 X 为 0.52–0.64 m，Y 为 0.12–0.24 m，Z 为 0.38–0.46 m，各方向步长为 40 mm。全程采用同一 TCP 朝向。固定组按仓库的网格展平顺序遍历 48 点。手动调小预算时，固定组从原顺序等距抽取相应数量的格点，主动组使用相同的初始化顺序，随后在剩余的完整网格中选点。每个尝试过的位置都从该组候选池移除。

两组都需要至少 3 组有效且不共线的对应点才能初始化。完整网格的前 3 个位置只沿 Z 轴变化，所以两组继续按原顺序拍摄，直到能解出外参和深度倍率。取得初始解后，主动组用当前估计预测每个剩余点的板心像素和原始轴向深度，给手眼外参 6 维和对数深度倍率 1 维建立局部 Fisher 信息矩阵。每次选择预期联合熵下降最多的预测可见点。所有剩余位置都无法评分时，主动组取剩余编号最小的点继续采集。[RGB-D 选点代码](handeye/cvg25_nbv.py)

评分把像素横、纵测量的标准差各设为 0.5 px，轴向深度的标准差设为 1 mm，三个分量按独立噪声加权。这些值是本实验预设的相对权重，尚未经该相机的独立重复测量标定。实际的 CVG25 求解器仍以三维点对的配准误差拟合外参和深度倍率。

CVG25 在本台架使用 ChArUco 中心角点 ID 17，其板面坐标为 (0.100, 0.075, 0) m，夹具给出的 `Link_Base` 坐标为 (1.120, 0.150, 0.525) m。使用实物时需实测这个基座坐标。已识别的中心角点和同帧深度图供求解器使用，校正深度等于原始轴向深度乘以输出倍率。中心未检出或中心深度无效的帧会计入失败并显示原因。留出评估使用独立图像中检测到的板角点。

CVG25 的外参求解沿用上游的眼在手 RGB-D 配准流程。Nelder–Mead 从深度倍率 1.0 开始搜索。每尝试一个倍率，先用它校正深度，再用 SVD 求出最匹配这批三维点对的旋转和平移，以点对之间的均方根距离评估该倍率。最终输出相机相对 TCP 的位姿和深度倍率。此前天机版生成的结果使用深度倍率的解析最小二乘解。[上游求解代码（固定版本）](https://github.com/cvg25/hand-eye_calibration/blob/0352691baa1dc232feb22fdd20426db0a1c58106/calibrate.py#L132-L188) · [MIT 许可证](third_party/cvg25/LICENSE)

### 三种数据来源

- **Isaac 回放** 随方法自动选用相应的整机图库。两种 CVG25 方法共用网格图库，候选池与测试视点独立。配对图库清单记录了本次采集的测试视点。选中一个训练位置后才读取其 RGB-D。原有纯 RGB 数据集仍可显式指定给 Park–Martin。
- **Isaac 实时采图** 渲染本轮新图。小预算、单方法和跨候选集合对比按方法实际选中的点拍摄，同一轮重复选中同一位置可共享第一次拍到的观测。只运行两条原网格基线且均取满 48 点时，沿用完整网格配对采集流程。训练图与留出图分别保存。CVG25 读取同步 RGB 和以米为单位的轴向深度。
- **快速针孔仿真** 通过 URDF 正运动学和已知几何生成带像素噪声、亮度变化和模糊的板面图像。CVG25 模式下的深度来自像素射线与有限板面的交点。这个渲染器只绘制板面。

命令行在本目录运行。配对入口的默认采图方式与桌面一致。复算 CRV 的选点时，使用该方法采集的图库。基础 CRV 的图库记录 48 个候选指令，两个消融和最终版的图库记录 192 个候选及实际采到的图像。

```powershell
python -m handeye.paired_experiment --backend isaac-live
python -m handeye.paired_experiment --backend isaac-live --methods cvg25_grid cvg25_nbv crv_board_pose --budget 48 --seeds 7 19 42
python -m handeye.paired_experiment --robot-version 809 --backend replay
python -m handeye.paired_experiment --robot-version 809 --methods cvg25_grid cvg25_nbv --budget 12 --backend replay
python -m handeye.paired_experiment --methods random --budget 8 --backend pinhole
python -m handeye.experiment --robot-version 809 --backend replay --method information --budget 12
D:\Isaac\Sim\python.bat -m handeye.experiment --backend isaac-live --method cvg25_grid --budget 48
D:\Isaac\Sim\python.bat -m handeye.experiment --backend isaac-live --method cvg25_nbv --budget 48
```

桌面实验台使用 Python、NumPy、SciPy、Pillow 和 Isaac 随附的 OpenCV。移到其他机器时，轻量模式需要 Python 3.10+、NumPy、Pillow、Tk 和含 aruco 模块的 OpenCV 4.8+，使用 CVG25 求解器的方法还需要 SciPy，配对实验绘图需要 Matplotlib。Isaac 后端使用本机的 Isaac Sim 6.2。

## 怎么判断选点是否有效

`results/tianji/<运行编号>/summary.json` 保存最终手眼矩阵及主要误差。`curve.csv` 保存每一次采图后的误差，可比较相同预算下的精度或达到同一精度需要的帧数。`images/`、`measurements.json` 保存选中的图片、TCP 姿态和检测结果。批量运行的跨种子比较在 `benchmarks/tianji/<运行编号>/comparison.csv`。

CVG25 的 `images/depth_*.npy` 是与 RGB 图同分辨率的原始轴向深度图。`measurements.json` 保存每个有效视点的中心像素与采样深度，`summary.json` 保存固定参考点、深度倍率 `depth_scale` 和三维配准 RMSE（`registration_rmse_m`，米）。实验台以毫米显示该配准误差。

两种网格方法在每次拍摄前向 `decisions.jsonl` 写入所选视点与决策阶段。NBV 在线选点阶段额外写入候选得分和所选点的 `predicted_gain`，单位为 nat。固定组的预排列表保存在 `acquisition_plan.json`。全部拍摄结束后统一计算 `curve.csv` 中的 `heldout_reduction_px`，即前一步减本步的留出误差，保留误差变大时的负值。首次形成可评估估计前该字段为空。有估计后采图失败，原估计继续使用，改善量为零。桌面点击 NBV 采图记录可查看该步的预测和实测值。

在同一轮两组确实使用相同格点观测和相同求解器时，第 48 步的最终解应在数值精度内一致。比较每步精度、曲线和达标拍数可以判断哪种顺序更早得到可用标定。可用拍前预测增益和实际留出误差下降量检验分数的预测能力，分析时应区分有效且更新了估计的步骤（`fit_updated`）与检测失败的步骤。单条轨迹上的相关性还受剩余候选和采图阶段影响，比较同一历史状态的所有候选可进一步检验选点排序。

- **平移误差（mm）和旋转误差（°）** 衡量估计外参与仿真中安装外参的偏差。仿真真值只参与仿真生成和事后评估。
- **留出重投影 RMSE（px）** 使用已采帧估计出的 X、Y，把已知板点投影到 6 个独立视点，与那里实际检测到的角点比较。每次运行在完成全部策略决策后才处理留出帧。检测成功数与失败原因也保存在摘要中。
- **单帧 PnP RMSE（px）** 反映该张图像本身的板位姿拟合质量。策略比较优先使用独立留出误差及外参误差。

## 四篇文献怎么接入

下面的接口支持改写评分函数和奖励。随机选点、TCP 位姿多样性和局部信息增益是实验对照。已有基线和强化学习接口均属于本项目的实现。

| 文献 | 在本实验台可改的部分 |
| --- | --- |
| CRV 2023，*Next-Best-View Selection for Robot Eye-in-Hand Calibration* | 论文用多个特征点估计手眼外参和板位姿，从给定的机器人候选姿态中选取 12 维联合熵降最大的一拍。实机采集采用多处观察位置，末端始终指向工作站中心，并固定画面内滚转。本项目的 CRV 用 ChArUco 角点建立 12 维信息矩阵，消去未知板位姿后按手眼外参的预期信息增益选点。最终版还加入质量评分和连续退火。[论文全文，算法 1 与实机实验](https://arxiv.org/pdf/2303.06766) |
| *The Visual Computer* 2023，*Active hand-eye calibration via online accuracy-driven next-best-view selection* | `dvqf` 移植作者实机 RGB-D 入口的评分和平均手腕指令，并适配天机的初始化、ChArUco 和求解。`cvg25_dvqf` 把同一评分用于固定网格三方对照。[作者代码](https://github.com/Dec-twinkle/handeye_sim/blob/32d081ca4bbdbd1fd9e0938bda8e6255778a9b96/auto/auto_handeye_real_world_depth2.py) · [DOI](https://doi.org/10.1007/s00371-021-02336-7) |
| *Advanced Engineering Informatics* 2025，*A data-efficient and general-purpose hand–eye calibration method for robotic systems using next best view* | 使用相同初始化、留出视点和采图预算对比数据效率，按累计帧数绘制精度曲线。论文对应的方法可作为独立策略加入。[DOI](https://doi.org/10.1016/j.aei.2025.103432) |
| *Industrial Robot* 2026，*NBP-CalibDRL* | 论文包含聚类初始化、DRL 视距调整与价值学习。这里提供固定候选池的离散选点环境和动作掩码；选择动作可以改变相机位置、朝向和距板距离。精确复现其动作定义、网络和训练流程属于后续算法工作。期刊卷期为 2026 年，在线发表于 2025 年。[DOI](https://doi.org/10.1108/IR-12-2024-0556) |

### 训练接口

`handeye.rl_env.HandEyeEnv` 提供 `reset` 和 `step`。示例奖励使用已采视点的留一交叉验证误差改善量，扣除采图成本和检测失败惩罚。留出测试图像和仿真外参不参与奖励。用动作掩码限制策略采样，然后接入自己的训练器。

```python
import numpy as np
from handeye.rl_env import HandEyeEnv

env = HandEyeEnv(budget=12)
obs, info = env.reset(seed=7)
done = False
while not done:
    view_id = int(np.flatnonzero(obs["action_mask"])[0])
    obs, reward, terminated, truncated, info = env.step(view_id)
    done = terminated or truncated
```

</details>
