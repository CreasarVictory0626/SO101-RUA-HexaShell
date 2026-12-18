# 🤖 SO101-RUA-HexaShell

**让大模型写代码控机械臂：HexaShell / X-Harness 机器人编码智能体在桌面 SO-101 机械臂上的仿真与真机自演化全链路实证**

> **作者 / 汇报人**：朱庆帅（26215642，中山大学，zhuqs@mail2.sysu.edu.cn）  
> **参考框架**：*HexaShell* (`arXiv:2610.23479`, 2026) & Google Research *Toward Agentic Robotics / X-Harness* (`google-research/x-as-policies`) & `Ekumen-OS/GeminiRobotics-SO101`

---

## 🖼️ 学术海报总览

![学术海报预览](poster/plan1_preview-1.png)

- 📄 最终高清海报 PDF：[26215642_朱庆帅_HexaShell_SO101.pdf](poster/26215642_朱庆帅_HexaShell_SO101.pdf)（16:9，960×540 pt）
- 📊 同步 PowerPoint：[26215642_朱庆帅_HexaShell_SO101.pptx](poster/26215642_朱庆帅_HexaShell_SO101.pptx)
- 🎙️ 3 分钟上台口播稿与问答：[plan1_presentation_script.md](poster/plan1_presentation_script.md)

---

## 🎯 核心实验结果一览

零端到端 VLA 微调、零深度相机，仅使用 **Google Gemini Robotics-ER 2** + **本地 RTX 5090D（Grounding DINO + SAM 2.1）** + **手机俯拍 A4 纸 ArUco 单应性标定** + **桌面 6-DOF SO-101 机械臂**：

### 1. MuJoCo 仿真三档提速对比 & 盲测泛化

| 控制范式 | 单次耗时 | 测试期 VLM 调用 | 5090D 视觉调用 | 备注与实录视频 |
| :--- | :---: | :---: | :---: | :--- |
| **纯在线 Gemini Live API** | `42.75 s` | 10 次 | 0 | [sim_pure_gemini_api_demo.mp4](demos/sim_pure_gemini_api_demo.mp4) |
| **半在线看门狗（Watchdog + Gemini 救援）** | `30.05 s` | 1 次 | 本地颜色/视觉 | [sim_xharness_semionline_gemini.mp4](demos/sim_xharness_semionline_gemini.mp4) |
| **演化冻结离线策略 + 5090D（Seed 0）** | **`14.42 s`（2.96× 提速）** | **0 次** | 1 次 | [sim_full_xharness_seed0_5090d.mp4](demos/sim_full_xharness_seed0_5090d.mp4) |
| **演化冻结离线策略 + 未见扰动恢复（Seed 3）** | `28.59 s` | **0 次** | 3 次 | [sim_full_xharness_seed3_perturb_5090d.mp4](demos/sim_full_xharness_seed3_perturb_5090d.mp4) |

- **EvolutionLoop 演化效率**：`25.5 s`、仅 `2` 次 API 调用即从 Round 0 (`4/5`) 晋升至 Round 1 (`5/5`, `100%`)，并通过 `SplitGuard` 严格隔离的未见测试集 **`4/4 (100%)`** 盲测（详见 [evolution_summary.json](evolved/evolution_summary.json) 与 [FROZEN.json](evolved/FROZEN.json)）。

### 2. 真机零样本迁移（Zero-Shot Sim-to-Real）

将 MuJoCo 仿真里冻结的同一份策略代码 [gemini_robotics_er2_so101.py](evolved/gemini_robotics_er2_so101.py) **零代码修改**直接迁移至桌面物理 SO-101 机械臂抓取真实黑笔：
- 首试一次成功，总耗时 **`21.76 s`**，测试期 **`0` 次 VLM 调用**，5090D 感知 `1` 次（`663 ms`，SAM 2 IoU `0.93`），策略中位决策 **`0.028 ms`**。
- 实录视频：[real_xharness_pen_5090d.mp4](demos/real_xharness_pen_5090d.mp4) | 关键帧：[real_xharness_pen_keyframes.png](demos/real_xharness_pen_keyframes.png)

### 3. 真机失败驱动视觉自演化（黑笔入橙色笔筒 · Round 0 → Round 3）

![真机 Round 3 完整入筒三连帧](poster/figures/so101_real_strip.png)

全程不手写任务策略，完全由 **Gemini Robotics-ER 2 读取真实失败视频帧自主改代码**，每轮经 Google 官方 `x_harness.ProgramHost` AST 安全审计：

| 轮次 | 策略文件 & 耗时 | Gemini 自主诊断与代码演化 | 真机实测结果 |
| :---: | :--- | :--- | :--- |
| **Round 0** | [real_pen_in_holder_gemini.py](evolved/real_pen_in_holder_gemini.py) (`18.5s`) | 看桌面图现写 88 行闭环策略（双目标检测 + `45°` 倾角入筒） | 精准抓稳并对准杯口，但松爪时**笔夹勾在黑爪上被带出**（[视频](demos/real_xharness_pen_in_holder_5090d.mp4)） |
| **Round 1** | [real_pen_in_holder_gemini_r1.py](evolved/real_pen_in_holder_gemini_r1.py) (`12.5s`) | 看 R0 挂爪帧，自主发明 **`SHAKE` 腕部反转（`85°→-30°`）** 脱钩 | 实跑暴露落地竖放黑笔与默认 `roll=0°` 夹爪朝向错配 |
| **Round 2** | [real_pen_in_holder_gemini_r2.py](evolved/real_pen_in_holder_gemini_r2.py) (`22.2s`) | 看 R1 抓空帧，读取 SAM 2 `mask_box` 长宽比实现 **`90°/0°` 自适应转腕抓握** | **一把抓起竖笔（`27.2°`）**，但横移漏保姿导致甩腕蹭杯沿掉落 |
| **Round 3 ✓** | [real_pen_in_holder_gemini_r3.py](evolved/real_pen_in_holder_gemini_r3.py) (`11.1s`) | 看 R2 掉落帧，补齐 **`178 mm` 高位过障 + 横移保姿 + `SHAKE` 脱钩**并 SHA-256 冻结 | **一把抓起（`27.2°`）→ `45°` 倾角入筒 → `-30°` 甩脱，稳立笔筒内！耗时 `25.44 s`，`0` 次 VLM，决策 `0.027 ms`**（[胜利视频](demos/real_xharness_pen_in_holder_r3_evolved.mp4)） |

完整进化账本与冻结清单：[real_pen_in_holder_rounds.json](evolved/real_pen_in_holder_rounds.json) | [FROZEN_real_pen_in_holder.json](evolved/FROZEN_real_pen_in_holder.json)

---

## 📁 仓库结构

```text
SO101-RUA-HexaShell/
├── poster/          # 学术海报 PDF / PPTX / HTML 源码、高清预览图与 3 分钟上台口播稿
├── calibration/     # 1:1 可打印 A4 ArUco 桌面标定垫、摆放示意图与实测标定参数
├── scripts/         # MuJoCo 基准注册、EvolutionLoop 演化脚本、真机 4-DoF 运行器与 5090D 感知启动脚本
├── evolved/         # Gemini 自主生成并经 AST 审计 / SHA-256 冻结的仿真与真机 R0→R3 策略与进化日志
├── demos/           # 仿真对比视频与真机零样本/自演化实拍 MP4 及关键帧图
└── .env.example     # 环境变量模板（不含任何真实 API Key）
```

---

## 🚀 快速复现指引

1. **基础依赖**：
   - 安装 [Ekumen-OS/GeminiRobotics-SO101](https://github.com/Ekumen-OS/GeminiRobotics-SO101) 与 [google-research/x-as-policies](https://github.com/google-research/x-as-policies)。
   - 复制 `.env.example` 为 `.env`，填入你自己的 `GOOGLE_API_KEY`。
2. **启动远程 GPU 感知服务（Grounding DINO + SAM 2.1）**：
   ```bash
   # 在 GPU 服务器运行
   bash scripts/start_5090d_perception.sh
   # 在本机建立 SSH 隧道
   ssh -N -L 127.0.0.1:8765:127.0.0.1:8765 <user>@<gpu-server>
   ```
3. **运行仿真官方 EvolutionLoop**：
   ```bash
   python scripts/run_so101_evolution.py --model gemini-robotics-er-2-preview --effort low
   ```
4. **打印桌面标定垫 & 运行真机冻结策略（0 次测试期 VLM 调用）**：
   - 按 100% 原始尺寸打印 [SO101_A4_ArUco_Mat_1to1.pdf](calibration/SO101_A4_ArUco_Mat_1to1.pdf)，参照 [SO101_A4_placement_guide.png](calibration/SO101_A4_placement_guide.png) 摆放。
   - 真机抓笔零样本迁移：`python scripts/run_real_xharness.py`
   - 真机黑笔入橙色笔筒（Round 3 冻结策略）：
     ```bash
     python scripts/run_real_pen_in_holder.py \
       --program evolved/real_pen_in_holder_gemini_r3.py \
       --out real_xharness_pen_in_holder_r3_evolved.mp4 \
       --round-tag R3
     ```
