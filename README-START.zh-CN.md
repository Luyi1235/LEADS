# LEADS × RCAIDE GUI Windows 便携版

适用 Windows x64。先将整个 ZIP 解压到一个可写目录（建议用较短的路径），再双击 `Start-LEADS.cmd`。包内提供 Python 3.11.9、GUI 依赖和固定的 RCAIDE 运行源码，可离线运行。

- 在 **Tools → 737 - HWB - BWB Continuous Layout…** 打开双发连续构型。拖动滑条后可查看对应的 Vehicle Setup、Configurations、Analyses Setup 和 Mission Setup。
- 在 **Run Mission** 页点击 **Simulate Mission**。在求解过程中，任务页会显示进度，航段完成后更新可用曲线。每次 Mission 最多运行 10 分钟，新任务的 `mission.json` 和 `solver.log` 保存在 `LEADS/validation-results/hybrid-wing-body/mission-runs/`。
- 查看随包附带的结果，在 **Results Viewer** 中选择连续构型 Mission 归档，选中 `32.4% | PASS`，点击 **Show Mission Plots**。完整截图、JSON 和日志位于 `LEADS/validation-results/hybrid-wing-body/`。

32.4% 示例的爬升、巡航和下降通过该工况的求解及配平残差检查。该示例的最小静稳定裕度约为 −2.08% MAC。滑条支持构建其他过渡比例，任务收敛和静稳定性需要逐工况判断。

| 组件 | 提交 |
| --- | --- |
| LEADS | `ebddeb64a9d8192db9e8d7c275e1be7458d30946` |
| RCAIDE_GUI | `6a430f56ac3e3b2e4c363bae0117592199808e1d` |
| RCAIDE | `32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469` |

`runtime/` 附带包内依赖及各包元数据。RCAIDE 运行源码、许可证及 Mission 使用的数据随包提供。RCAIDE 的完整上游项目树可按表中的提交获取。
