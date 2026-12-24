[简体中文](README.md) · **English**

# GUI Agent — Mobile Agent with CoAT Reasoning

A VLM-based GUI agent that decides each next mobile action from screen screenshots to complete cross-app tasks (shopping checkout, video search, posting comments, etc.). This is the competition entry for the **ZTE GuPeng Intelligent Agent Competition (Intelligent Agent track)**, with ~1,070 lines of Python in the core agent.

![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)
![lines](https://img.shields.io/badge/core-1070%20lines-blue)

## Engineering Challenges Addressed

Long-horizon VLM phone control commonly fails in four ways: acting without reasoning, losing track of the goal as history grows, repeating the same mistaken action, and clicking invalid edge coordinates. This project combines mitigations for all four inside a single agent loop.

## Core Mechanisms

- **CoAT chain-of-action reasoning**: Each step emits a three-part structured output (observation analysis → decision reasoning → action execution), writing the extracted thought into history for interpretability.
- **Multi-layer loop detection**: Combines consecutive identical action+argument checks with screenshot MD5 comparison. When a loop is detected, it executes an adaptive SCROLL to escape rather than blind retrying.
- **Action-specific failure reflection**: Generates targeted failure analysis and strategy suggestions conditioned on the previous action type (CLICK / SCROLL / TYPE).
- **Three-tier memory compression**: Keeps the latest 5 steps verbatim, summarizes earlier history by action counts, and records `page_changed` flags to track action effectiveness.
- **Spatial prompt grounding**: Provides a 3×3 screen grid reference and UI bands (status bar / navigation / content / bottom bar) to improve VLM localization accuracy.
- **Adaptive action generation**: Dynamic scroll magnitudes (200–400), inward clamping of click coordinates away from screen edges, and a three-tier app-name resolver (exact alias → substring match → instruction keyword inference).
- **Resilient output parsing**: Four-tier parser fallback (standard format / function call format / action block / keyword fallback), API retries, and a safe default action to prevent formatting glitches from aborting a task.

## Related Work & Original Contributions

The design draws on ideas from CoAT (Fudan DISC), MobileAgent (Alibaba), SeeClick (Nanjing University) and AppAgent (Tencent). Engineering mechanisms implemented specifically for this competition project include CLICK↔TYPE oscillation detection and forced escape, consecutive ineffective-click detection, action-conditioned failure reflection prompts, adaptive scroll sizing, the three-tier app-name mapping table, and the four-tier output parser.

Further reading in this repository (in Chinese):
- `GUI_Agent_调研报告.md`: survey notes on related papers and methods
- `doc/算法设计说明文档.md`: detailed algorithm design document

## Repository Layout

```text
├── README.md / README.en.md    # Chinese & English READMEs
├── GUI_Agent_调研报告.md
├── doc/算法设计说明文档.md
├── src/
│   ├── agent.py                # Main agent (~1,070 lines)
│   ├── agent_base.py           # Base class and action constants
│   ├── requirements.txt
│   └── utils/image_utils.py
└── submission/                 # Competition submission package
```

## Testing & Running

Core logic in `src/agent.py` — action parsing (`_parse_action`), app-name mapping (`_resolve_app_name`), coordinate clamping (`_clamp_click_coordinates`) and loop detection (`_detect_loop`) — is decoupled from physical devices and can be unit-tested directly. Live model calls require configuring credentials/endpoints for your VLM provider; see `src/requirements.txt` for dependencies.

## License
MIT © 2026 EZnoEasy
