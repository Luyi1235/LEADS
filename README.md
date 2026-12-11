# LEADS × RCAIDE GUI

LEADS 将双发 **737 → HWB → BWB** 连续构型接入 RCAIDE 桌面 GUI。滑条选择构型后，可以查看三维外形及对应的 Vehicle Setup、Configurations、Analyses Setup 和 Mission Setup，并对当前构型运行 VLM 或爬升、巡航、下降任务。

## Windows 便携版

下载 `LEADS-Windows-x64-2026-12-11.zip`，完整解压到可写目录，双击 `Start-LEADS.cmd`。包内自带 Python 3.11 和运行依赖，无需安装到系统环境。[GitHub Releases 下载页](https://github.com/Luyi1235/LEADS/releases/tag/windows-portable-2026-12-11)

## 从 main 安装源码版

在 Windows PowerShell 中使用 Git 和 Python 3.11。这些命令会在检出目录中创建独立的 `.venv`。`RCAIDE_GUI/` 随 `main` 一起检出，`upstream/RCAIDE_LEADS/` 是固定版本的上游子模块。

```powershell
git clone --branch main --recurse-submodules https://github.com/Luyi1235/LEADS.git
Set-Location LEADS
py -3.11 -m venv .venv
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $python -m pip install -e .\upstream\RCAIDE_LEADS -e '.[visualization]' -e .\RCAIDE_GUI
$env:OPENBLAS_NUM_THREADS = '1'
& $python .\RCAIDE_GUI\main.py
```

如果已经检出源码，切到 `main` 并执行 `git submodule update --init --recursive`，然后从创建 `.venv` 的步骤开始。RCAIDE 固定在 `32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469`。

## 在 GUI 中操作

1. 打开 **Tools → 737 - HWB - BWB Continuous Layout…**。拖动滑条或输入百分比，旁边的三个按钮可以跳到 737、50% HWB 和 BWB。
2. 切换到四个设置页查看当前构型的输入。做单工况气动和配平初筛时，选 **Tools → Evaluate Current Layout (VLM)…**。
3. 在 **Run Mission** 页点击 **Simulate Mission**，确认当前比例。曲线会随着各航段完成而更新。每次求解最多 10 分钟，任务 JSON 和求解日志写入 `validation-results/hybrid-wing-body/mission-runs/`。
4. 无需重跑也可以看结果。在 **Results Viewer → Continuous Layout Missions** 选择 **32.4% | PASS**，点击 **Show Mission Plots**。

![32.4% 构型的 Mission 曲线](validation-results/hybrid-wing-body/continuous-mission-plots-324.png)

32.4% 示例的三个航段均通过配平残差门槛，总航程约 315.9 km，耗油约 1,038.8 kg，最小纵向静稳定裕度为 −2.08% MAC。滑条上的其他构型使用同一套输入生成流程，求解与静稳定性须按工况判定。当前质量、惯量和推进采用概念模型。[Mission JSON](validation-results/hybrid-wing-body/mission-runs/0.324-1cbacdcb/mission.json) · [求解日志](validation-results/hybrid-wing-body/mission-runs/0.324-1cbacdcb/solver.log)

## 开发和验证资料

- 连续布局的建模假设、样本和命令见[工作站演示记录](docs/hybrid_wing_body_workstation.md)。该记录也保留了早期的双仓检出方式。
- 六项目标的原始验收范围见[验收说明](docs/acceptance_stage_v0.1.md)。研究目标和已有验证见[研究状态记录](docs/research_status.md)。
