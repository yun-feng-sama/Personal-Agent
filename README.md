# Personal Agent

基于 DeepSeek API 的命令行对话助手，支持流式输出与思考过程展示。

## 功能

- 调用 DeepSeek `deepseek-flash` 模型
- 实时流式打印思考过程（reasoning）与最终回答
- 多轮对话历史在当前会话内保留
- 输入 `-1` 退出

## 环境要求

- Python 3.10+
- DeepSeek API Key

## 安装

```bash
pip install -e .
```

依赖（见 `pyproject.toml`）会随安装自动拉取。

## 配置

设置环境变量 `DEEPSEEK_API_KEY`：

Windows PowerShell:

```powershell
$env:DEEPSEEK_API_KEY="你的 API Key"
```

macOS / Linux:

```bash
export DEEPSEEK_API_KEY="你的 API Key"
```

## 运行

```bash
python main.py
```

按提示输入内容，输入 `-1` 退出。

## 测试

```bash
pytest -q
```

## 项目结构

- `main.py` — 对话入口
- `pyproject.toml` — 项目元数据与依赖
