**简体中文** · [English](README.en.md)

# GUI Agent — 基于 CoAT 的手机自主操作智能体

基于多模态大模型（VLM）的 GUI Agent，通过读取界面截图自主决定下一步操作，完成跨 App 的复杂任务（电商下单、视频搜索、评论发布等）。本项目为中兴捧月智能代理比赛（智能代理赛道）的参赛实现，核心代码约 1070 行 Python。

![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)
![lines](https://img.shields.io/badge/core-1070%20lines-blue)

## 解决的工程问题

让 VLM 操控手机时，工程上有四个反复出现的失败模式：模型不思考直接点击、历史变长后目标迷失、点错后原地打转、坐标落在屏幕边缘无效区。本项目把四类防护集成在同一套推理循环中，提升长程任务的稳定完成能力。

## 核心机制

- **CoAT 行动思维链**：每步执行「观察分析 → 思考决策 → 操作执行」三段结构化输出，抽取 thought 写入历史，让决策过程可解释。
- **多层防循环检测**：动作+参数连续重复检测与截图 MD5 哈希比对双通道；检测到循环时采用自适应 SCROLL 突破而非原地重试。
- **按动作类型的失败反思**：针对上一次动作类型（CLICK / SCROLL / TYPE）生成具体的失败分析与策略调整建议。
- **三级历史记忆压缩**：保留最近 5 步完整记录 + 早期步骤按动作类型摘要 + 记录 `page_changed` 操作效果，兼顾上下文长度与决策连贯性。
- **空间感知提示词**：内置屏幕九宫格坐标参考与 UI 区域分带（状态栏 / 导航栏 / 内容区 / 底部栏），提升 VLM 定位精度。
- **自适应动作生成**：滚动量随页面变化动态调整（200–400）、点击坐标边界安全内缩、APP 名称三级映射（精确别名 → 包含匹配 → 指令关键词推断）。
- **鲁棒输出解析**：四层解析回退（标准格式 / 函数格式 / 操作执行段 / 关键词兜底）+ API 调用重试 + 默认安全动作，降低格式偏差导致任务中断的概率。

## 参考工作与自有实现

设计上参考了 CoAT（复旦 DISC）、MobileAgent（阿里）、SeeClick（南京大学）、AppAgent（腾讯）等公开工作的思路。比赛工程中的自有实现包括：CLICK↔TYPE 摇摆检测与强制突破、连续无效点击识别、按动作类型分类的失败反思提示、滚动量自适应算法、APP 名称三级映射表、四层输出解析容错。

调研与详细设计文档：
- `GUI_Agent_调研报告.md`：相关论文与方法调研
- `doc/算法设计说明文档.md`：算法架构与实现细节

## 项目结构

```text
├── README.md / README.en.md    # 中英文说明文档
├── GUI_Agent_调研报告.md
├── doc/算法设计说明文档.md
├── src/
│   ├── agent.py                # 主 Agent（约 1070 行）
│   ├── agent_base.py           # 基类与动作常量
│   ├── requirements.txt
│   └── utils/image_utils.py
└── submission/                 # 比赛提交版本
```

## 运行与测试方式

`src/agent.py` 中的动作解析（`_parse_action`）、APP 名称映射（`_resolve_app_name`）、坐标边界内缩（`_clamp_click_coordinates`）与循环检测（`_detect_loop`）等核心逻辑不依赖真实手机设备，可单独导入进行单元测试。API 调用部分需根据模型服务接口配置环境变量或参数，依赖列表见 `src/requirements.txt`。

## License
MIT © 2026 EZnoEasy
