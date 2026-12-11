# 50% Hybrid Wing Body 工作站演示

在另一台工作机复现本版时，把 LEADS 和 GUI 分别检出为同级目录 `LEADS` 和 `RCAIDE_GUI`。本版 LEADS 使用 `feature/continuous-layout-mission-plots`，配套 GUI 使用同一 GitHub 仓库的 `gui/continuous-layout-mission-plots`，验证时的 GUI 提交是 `6a430f56ac3e3b2e4c363bae0117592199808e1d`。

```powershell
git clone --branch feature/continuous-layout-mission-plots --single-branch --recurse-submodules https://github.com/Luyi1235/LEADS.git LEADS
git clone --branch gui/continuous-layout-mission-plots --single-branch https://github.com/Luyi1235/LEADS.git RCAIDE_GUI
py -3.11 -m venv .acceptance/venv
Set-Location LEADS
$python = '..\.acceptance\venv\Scripts\python.exe'
& $python -m pip install -e upstream/RCAIDE_LEADS
& $python -m pip install -e '.[visualization]'
```

用同一个 `$python` 安装[验收说明](acceptance_stage_v0.1.md#rcaide-native-gui)第 2 步列出的 GUI 运行依赖，再从 `RCAIDE_GUI` 目录运行 `& $python main.py`。进入双发连续布局后，在 **Run Mission → Simulate Mission** 可按航段查看曲线。随仓库提供的 32.4% 样例可从 **Results Viewer → Continuous Layout Missions → Show Mission Plots** 打开。

32.4% 的三段均达到任务残差容差，最小静稳定裕度为 −2.08% MAC。 [结果 JSON](../validation-results/hybrid-wing-body/mission-runs/0.324-1cbacdcb/mission.json) · [求解日志](../validation-results/hybrid-wing-body/mission-runs/0.324-1cbacdcb/solver.log) · [完成截图](../validation-results/hybrid-wing-body/continuous-mission-plots-324.png)

下文也记录了工作站此前的诊断和试算，部分历史证据仅保存在原工作站。

打开工作区的 `打开 RCAIDE GUI.lnk`。在 **Home → Load aircraft** 选择 **LEADS - 50% Hybrid Wing Body**。也可用 **File → Open RCAIDE JSON** 打开 `RCAIDE_GUI/app_data/aircraft/LEADS - 50% Hybrid Wing Body.json`。**Vehicle Setup → Wings → main_wing** 可查看翼型截面和 Elevon 参数。若要查看机翼下方的发动机挂架，使用 **Side** 视角。

如需连续查看外形，从 **Tools → 737 - HWB - BWB Continuous Layout…** 打开，也可从 **Home → Load aircraft** 选择 **LEADS - 737-HWB-BWB Continuous Layout**。滑条默认停在 50%。可按 0.1 个百分点选择 0–100% 的构型，也可用 **737**、**50% HWB** 和 **BWB** 按钮跳到三个参考构型。选定比例后，点击 **Tools → Evaluate Current Layout (VLM)…**，选择 24×12、32×16 或 40×20 网格。程序用当前构型的截面、折叠尾翼和舵面生成 RCAIDE 升力面，计算升力、诱导阻力、俯仰力矩、静稳定裕度和单工况配平。37.1% 已在 GUI 中实际用 32×16 网格运行，配平通过，固定迎角的静稳定裕度为 −1.88% MAC。

50% 是跨布局路径上的设计锚点。机型采用六个展向截面、双外倾垂尾、双发布置和对称俯仰升降副翼。垂尾后端通过根部整流罩接合。稳定性初筛使用同一套主翼截面和垂尾。

| 检查 | 状态 | 结果 |
| --- | --- | --- |
| RCAIDE GUI 载入与 Elevon 编辑器 | PASS | 从 Home 实际载入。编辑器回读保留 Elevon 类型和 0.27 的舵面弦比 |
| 外形接合 | PASS | 采样检查覆盖垂尾根弦的 5% 至 99%，以及每个发动机挂架的代表性截面 |
| 3000 m、150 m/s 的直接 VLM | PASS | 24×12 与 32×16 网格均满足升力、俯仰系数残差 `1e-6` |
| 早期几何 | FAIL | 初始几何在 xCG＝10 m 时静稳定裕度为 −4.17% MAC。另一版垂尾在 32×16 网格上未配平。试算 JSON 均已保留 |
| 质量与推进 | WARN | 单工况采用概念输入 80,000 kg、xCG＝10 m。惯量和实际质量分布尚未建立。VLM 中未加入推力力矩、尾迹及安装阻力 |
| 连续外形路径 | PASS | 原生 GUI 实测滑条、跳转按钮及 Home / Tools 两个入口。采样检查 25%、65%、75% 的外形接合 |
| 连续构型气动初筛 | PASS | 在 3000 m、150 m/s、4° 迎角实算滑条上全部 1,001 个位置，均返回有限的升力、诱导阻力和俯仰力矩系数 |
| 网格敏感性 | WARN | 24×12 网格的 74.1% 和 74.3% 静稳定裕度无法判定。74.3% 的升力系数在 24×12、32×16、40×20 网格上依次为 −2.115、0.252、0.249 |
| 连续构型单工况配平抽验 | 6 PASS / 2 FAIL | 25% 在 24×12 网格失败，32×16 复算通过。93.2%、100% 两种网格均触及 +25° 舵偏上限，残差超标 |
| 连续构型 Mission 输入 | 1,001 BUILT | 全部滑条刻度均生成机翼和舵面、概念质量及惯量、油箱、双发网络和三段 Mission |
| 连续构型 GUI 页面联动 | PASS | 实测 0%、37.1%、50%、100% 的四个设置页面，关闭连续布局后恢复之前的机型和未保存的表单 |
| 连续构型 Mission 求解 | 4 PASS / 1 TIMEOUT | 0%、37.1%、50%、63.742% 的三段通过。100% 在爬升段达到 600 秒上限 |

| VLM 指标 | 24×12 | 32×16 |
| --- | ---: | ---: |
| 配平升力系数 | 0.18416 | 0.18416 |
| 诱导阻力系数 | 0.00312 | 0.00325 |
| 配平迎角 | 4.68° | 4.79° |
| 升降副翼偏角 | −5.67° | −5.96° |
| 静稳定裕度 | +8.11% MAC | +8.58% MAC |
| 按假设 ±25° 上限计算的剩余舵量 | 19.33° | 19.04° |

从工作区的 `LEADS` 目录运行以下命令复算和导出。两个脚本都接受翼展、根弦、后掠、扭转、垂尾高度、升降副翼弦比、质量及重心参数。修改后用相同参数复算和导出。

```powershell
& ..\.acceptance\venv\Scripts\python.exe scripts\validate_hybrid_wing_body.py --output validation-results\hybrid-wing-body\acceptance-vlm.json
& ..\.acceptance\venv\Scripts\python.exe scripts\export_hybrid_wing_body_gui.py --gui-root ..\RCAIDE_GUI
```

在工作区的 `RCAIDE_GUI` 目录可复算滑条上的任意比例，或按滑条分辨率批量运行。配平工况采用概念起飞质量和重心，固定迎角扫描中的静稳定裕度为负表示该假设下静不稳定。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$results = '..\LEADS\validation-results\hybrid-wing-body'
& ..\.acceptance\venv\Scripts\python.exe scripts\evaluate_hwb_layout.py --fractions 0.371 0.637 --trim --output "$results\continuous-vlm-custom.json"
& ..\.acceptance\venv\Scripts\python.exe scripts\evaluate_hwb_layout.py --samples 1001 --output "$results\continuous-vlm-all-slider-positions.json" --plot "$results\continuous-vlm-all-slider-positions.png"
```

`continuous-vlm-all-slider-positions.json` 和同名 PNG 保留了全区间的 24×12 网格原始结果。76% 左右的样本在假定重心下出现负静稳定裕度，准确计数为 756 点。`continuous-vlm-grid-*.json` 和 `continuous-vlm-outliers-*.json` 保留了抽样复算结果。命令行还能接受滑条刻度之间的比例，`continuous-vlm-off-tick.json` 记录了 37.137% 和 63.742% 两个点。

GUI 证据见 `continuous-vlm-gui-371-refined.png`，配平抽验见 `continuous-vlm-trim.json` 与 `continuous-vlm-trim-refined.json`。上表的 50% 独立 HWB 结果保存在 `acceptance-vlm.json`，外形接合与截图分别见 `native-loft-check.json` 和 `hwb-gui.png`。独立机型与滑条使用的重建升力面有各自的参考量。

在双发连续布局页面，可拖动滑条，也可在滑条旁的百分比框输入 `37.1` 并按 Enter。停下后，GUI 会生成该构型的任务输入。切换到 **Vehicle Setup** 可查看机翼、舵面、概念质量、油箱和双发网络，**Configurations** 显示当前构型，**Analyses Setup** 显示 VLM 与稳定性设置，**Mission Setup** 显示爬升、巡航和下降的设定。每个页面打开时都会同步到所选比例。生成的输入以只读方式展示，与任务求解共用同一套输入生成逻辑。关闭连续布局后，GUI 会恢复之前的机型和未保存的表单内容。

选好比例后，点击滑条旁的 **Run Mission**。也可从 **Tools → Run Mission for Current Layout…** 或原生 **Run Mission** 页启动。确认窗口会列出当前比例和任务输入。状态栏显示正在求解的航段，结果窗口给出各段状态，**Show Details…** 可查看残差，**Open results folder** 可打开原始 JSON 和日志。通过的任务会显示总航程、耗油和最小静稳定裕度。

默认任务爬升至 3,000 m，爬升率为 3 m/s，巡航速度为 150 m/s、巡航航段为 100 km，下降率为 5 m/s。爬升和下降的速度均为 135 m/s。初始载荷为 10 t，初始燃油为 8 t。每一段使用三个控制点和 24×12 VLM 网格。Mission 的求解容差为 `1e-6`，力与俯仰残差的验收门槛为 `1e-5`。单次 Mission 上限为 600 秒，超时会终止本次求解并保存已有日志。流程的超时测试在 1 秒上限下返回了 `TIMEOUT`，证据见 `native-mission-timeout-check/`。

Mission 按比例重建主翼、尾翼及舵面的 VLM 几何，用机翼截面建立油箱，沿滑条路径放置两台发动机。发动机统一使用参考 737 的循环模型。OEW 和等效起飞惯量采用概念估算，燃油由 RCAIDE 消耗，重心随之更新。配平中的舵偏按控制点进入 RCAIDE 直接 VLM，机体阻力采用该分析的原生阻力组合，纵向静稳定裕度由原生中性点和当前重心计算。当前模型采用固定起飞惯量，采用机翼升力面的几何表达，动态模态和独立机身气动尚未纳入。

从工作区的 `RCAIDE_GUI` 目录可复算任意比例。`--build-only` 只生成并检查输入。`continuous-mission-all-slider-inputs.json` 记录全部 1,001 个滑条位置的构建结果，`continuous-mission-build-audit.json` 保留 13 个位置的完整输入。

```powershell
$results = '..\LEADS\validation-results\hybrid-wing-body'
& ..\.acceptance\venv\Scripts\python.exe scripts\evaluate_hwb_mission.py --fraction 0.5 --output "$results\recheck-mission-50"
& ..\.acceptance\venv\Scripts\python.exe scripts\evaluate_hwb_mission.py --fraction 0.63742 --build-only --output "$results\recheck-inputs-63742"
& ..\.acceptance\venv\Scripts\python.exe ..\.acceptance\audit_hwb_mission_inputs.py --output "$results\recheck-all-slider-inputs.json"
```

37.1% 从 GUI 滑条旁的 **Run Mission** 实际启动。入口与四个设置页的截图见 `continuous-setup-*.png`，结果截图见 `continuous-mission-gui-371.png`，JSON 和日志在 `mission-runs/0.371-adbe08f6/`。63.742% 位于滑条两刻度之间，命令行实算结果在 `native-mission-hwb-63742-off-tick/`。两种构型均通过三段纵向配平，最小静稳定裕度分别为 −1.00% MAC 和 −9.65% MAC。

| 比例 | 爬升 / 巡航 / 下降 | 概念 OEW | 耗油 | 俯仰舵偏范围 | 最小静稳定裕度 | 用时 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0%（737 端点） | PASS / PASS / PASS | 37.26 t | 983.6 kg | +4.38° 至 +5.38° | +15.34% MAC | 481 s |
| 37.1%（GUI） | PASS / PASS / PASS | 42.05 t | 1,073.8 kg | −0.97° 至 −0.57° | −1.00% MAC | 161 s |
| 50%（HWB） | PASS / PASS / PASS | 43.00 t | 1,139.6 kg | −1.82° 至 −1.31° | +1.08% MAC | 109 s |
| 63.742% | PASS / PASS / PASS | 43.97 t | 1,165.0 kg | +2.34° 至 +3.67° | −9.65% MAC | 178 s |
| 100%（双发 BWB） | TIMEOUT / NOT RUN / NOT RUN | 48.26 t | — | — | — | 600 s 上限 |

同一设定航线下，四个通过样本总航程均为 315.9 km。其最大力残差为 `1.32e-7`，最大俯仰残差为 `4.82e-9`。航程、质量、重心、惯量、舵偏、油门和残差的原始记录保存在各次 `mission.json`。对比图为 `continuous-mission-samples.png`。端点结果和原始求解日志分别保存在 `native-mission-hwb-737-endpoint/` 与 `native-mission-hwb-bwb-endpoint/`。

`continuous-mission-endpoint-aero-check.json` 保存端点的单工况诊断。在 135 m/s、初始质量和重心下，双发 BWB 于 0 m 和 1,500 m 所需俯仰舵偏分别为 +21.41° 和 +24.21°。到 3,000 m 时达到 +25° 上限，仍有约 0.503 MN·m 的俯仰残差。该诊断只计算无黏升力和气动力矩，未计入推力力矩和燃油消耗。

50% 的第一次试跑在 BWB 客舱截面的质量预处理报错。改用通用主翼载体后，几何翼面零质量导致俯仰惯量计算产生 `NaN`。安装等效起飞惯量恢复了有限残差，随后确认直接 VLM 还需要逐控制点传入舵偏。各次失败和对应日志保存在 `native-mission-hwb-first/`、`native-mission-hwb-50/`、`native-mission-hwb-50-loaded-inertia/` 和 `native-mission-hwb-50-commanded/`。50% 修正后的原始数据保存在 `native-mission-hwb-50-commanded-trim/`。

连续外形相关的 19 项回归测试通过。GUI 全套回归共 50 项通过、21 项失败。通用加载测试对三份新增文件要求完整机型配置，其中连续布局文件由 GUI 作为路径描述文件载入。其余失败涉及原生示例的配置、控制量边界和动力与质量预处理。用例列表见 `gui-regression-summary.json`。

工作站为 Windows 11 专业版 64 位（构建 26300），使用工作区 `.acceptance/venv` 的 Python 3.11.9、NumPy 2.4.6、SciPy 1.17.1、PyQt 6.12.1、Qt 6.12.0、PyVista 0.49.3 和 VTK 9.7.2。LEADS 分支 `feature/acceptance-v0.1-demo-ready` 的本地基线为 `4d0e7ba005d6e4005c9d27a248297f66921621e7`，另含本地开发改动。RCAIDE 固定在 `32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469`。RCAIDE_GUI 基线为 `56429200e1e1a2ab0456521405e744c9e8058007`，另含本地 GUI 改动。
