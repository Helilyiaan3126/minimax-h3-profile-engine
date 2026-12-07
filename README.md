# MiniMax H3 Profile Engine · MiniMax H3 声明式工作流编译与调度引擎

[English](./README_EN.md) | **简体中文**

面向 **MiniMax H3**、**Krea-2**、**MOSS Image** 与 **RelayVSR**（ComfyUI 本地及云端 GPU）的**声明式工作流编译器、参数门禁与审核台引擎**。将上层创作分镜与底层脆弱的 ComfyUI 节点 ID 彻底隔离，内置 **`17*k + 5` 帧网格强制对齐**、提示词防冲突拦截、人工批次审批与可追溯 `*_receipt.json` 回执。

> **当前版本**：`v0.1.0`（无需 GPU 或私有模型权重，开箱即可离线跑通编译器、Web 审核台与全部 26 项单元测试）。

---

## 核心编译与门禁架构

```mermaid
flowchart LR
    S["声明式 Shot Spec<br/>(profile, prompt, refs, aspect, duration)"] --> C["src/compiler.py<br/>Schema 校验 + 17*k+5 帧网格 + 速度滑块门禁"]
    P["profiles/*.profile.json<br/>+ *.api.json 节点模板"] --> C
    C --> R["src/review_store.py<br/>批次队列与人工审批门禁"]
    R -- "仅已批准批次放行" --> E["src/executors.py<br/>本地 ComfyUI / 云端 (AutoDL / Colab)"]
    E --> O["成片输出 + *_receipt.json 真实回执"]
```

## 核心能力

- **声明式 Profile 动态热加载**：只需在 `profiles/` 放入 `*.profile.json` 与 `*.api.json` 模板，调用 `POST /api/profiles/reload` 即可注册新管线，无需改引擎源码。
- **硬编译防错门禁**：
  - 自动将视频时长对齐到 **`17*k + 5` 帧网格**（24 fps 下合法范围 `39`～`362` 帧）。
  - 当 Profile 启用 `uses_speed_slider` 时，自动拦截冲突的慢动作提示词。
  - 校验多参考图槽位数量与输入文件指纹。
- **人机协同批次审批**：自带 Web 审核台（`http://127.0.0.1:8199`）与 `h3` 命令行（`profiles / compile / approve / reject / run / status / upscale`）。
- **云端弹性 GPU 调度**：支持 AutoDL 共享盘零下载软链挂载（`autodl_pool.py`）与 Colab 隧道引导（`colab_pool.py`），敏感仓库与令牌均通过 `.env` 注入。

## 核对云端结果与复用实例

查看每个镜头的 `*_receipt.json`，可以核对运行器返回的输出路径、实际执行的工作流哈希和适配记录。有 2K 结果时，`video_path` 优先指向该版本。本地输入在暂存前会再次校验哈希。编译器会报告指向缺失节点的连接，并记录加载失败的 profile 文件。

同一批次内，相邻的 AutoDL 镜头若未指定实例，且云端配置、GPU、会话和释放设置相同，就会共用一次实例申请和部署。镜头依次执行，每镜单独写回执，最后按配置清理实例。

## 快速开始

1. **克隆并运行全部 26 项单元测试**（无需显卡）：
   ```bash
   git clone https://github.com/Helilyiaan3126/minimax-h3-profile-engine.git
   cd minimax-h3-profile-engine
   python -m unittest discover -s tests -p "test_*.py" -v
   ```
2. **查看全部固化管线 Profile**：
   ```bash
   python src/cli.py profiles
   ```
3. **启动审核台 Web 服务**：
   ```bash
   python src/cli.py serve
   ```
   浏览器打开 **`http://127.0.0.1:8199`**。
4. **配置本地或云端路径**：参考 `.env.example` 创建 `.env`（已被 `.gitignore` 忽略），按需调整 `engine_config.json`（模板见 `engine_config.example.json`）中的 ComfyUI 地址与模型目录。

## 开源协议

[MIT](./LICENSE) © 2026 HeLilyian3126
