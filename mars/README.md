# mars/ 目录说明

本目录承载 cv-cuda-mars 移植项目的全部新增文件（上游源码树保持原始结构，不重组）。

## 目录职责

| 路径 | 职责 |
|---|---|
| `README.md` | 本文件：目录总说明 |
| `QUICK_START.md` | 详细编译/验证/运行步骤（根 README 只留可复制代码块） |
| `ENV.md` | 真机环境快照（SDK/驱动/工具链/环境变量/wheelhouse；无 IP/凭据） |
| `PERF.md` | 性能基准与优化台账（对照口径 + 实测绝对值 + 优化空间结论） |
| `benchmarks/` | 性能基准脚本与原始结果数据 |
| `PROMPT.md` | 完整提示词（README「提示词」节入口；结构化文档） |
| `docs/` | 项目文档：逐项清单、PORT-HISTORY、KNOWN-ISSUES、PORT-DIFF、UPSTREAM-TRACK |
| `reports/` | 测试报告与覆盖类别清单（四态；覆盖率摘要） |
| `ops/` | 算子测试明细脚本与报告（算子库项目类型目录） |
| `samples/` | Demo 案例（一案例一文件夹：入口/数据/结果/README） |
| `tests/` | 功能测试代码（`run_all.sh` 一键运行；可复现门禁） |
| `requirements.txt` | Python 依赖（精确版本，单一事实源） |
| `scripts/` | 依赖安装/工具脚本（`install_deps.sh` 离线感知） |
| `README.orig.md` | 上游 README 备份（移植前原样保留） |

## 维护技能

本目录结构与内容规范由以下技能维护（技能不随仓推送，仅列名）：

- `mars-hpcc-github` —— 目录结构/README/AGENTS/发布规范总纲
- `mars-hpcc-offline-build` —— 离线真卡构建方法论（cu-bridge 纯 CUDA cmake 案例出处）
- `mars-hpcc-cv-cuda` —— 本项目专属维护技能（移植经验/已知限制/验证口径）
- `mars-hpcc-audit` —— 推送前红线审计门禁

## 与根目录 README / AGENTS.md 的分工

- 根 `README.md`：面向用户的入口（十节）；编译/验证/运行只留可复制代码块。
- 根 `AGENTS.md`：约束、条件、过程描述、实机踩坑、验证状态与审计记录。
- 本目录：详细步骤（QUICK_START/ENV）、逐项清单（docs/reports）、可复现测试（tests）、
  性能台账（PERF/benchmarks）、Demo（samples）。