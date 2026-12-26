# Personal Agent

基于 DeepSeek API 的命令行对话助手，支持流式输出与思考过程展示。

## 功能

- 调用 DeepSeek `deepseek-flash` 模型
- 实时流式打印思考过程（reasoning）与最终回答
- 支持手动传入 `api_key` / `base_url`，或使用环境变量与默认 DeepSeek 地址
- 输入 `-1` 结束本轮输入

## 环境要求

- Python 3.10+
- DeepSeek API Key（也可在运行时手动输入）

## 安装

在项目根目录创建并激活虚拟环境（`.venv`）：

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

若 PowerShell 提示禁止运行脚本，可先执行 `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`。

Windows CMD:

```cmd
python -m venv .venv
.\.venv\Scripts\activate.bat
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

激活后先按锁定文件安装依赖，再以 `--no-deps` 安装本项目（避免 `pip` 按 `pyproject.toml` 中的 `>=` 重新解析并升级依赖）：

```bash
pip install -r requirements.lock
pip install --no-deps -e .
```

`requirements.lock` 由当前 `.venv` 的 `pip freeze` 生成，固定了 `openai`、`pytest` 及其全部传递依赖的实际版本；退出虚拟环境执行 `deactivate`。

## 配置

使用环境变量模式时，设置 `DEEPSEEK_API_KEY`：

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
python src/main.py
```

按提示操作：

1. 选择 `1.对话` 进入对话（当前 `2.敬请期待……` 为占位）
2. 选择 API 传入模式：`1.传入api_key` 或 `2.使用环境变量API`
3. 选择 base_url 传入模式：`1.传入base_url` 或 `2.使用默认base_url(DeepSeek)`
4. 按 `User(-1 exit): ` 提示输入内容，输入 `-1` 结束输入

## 测试

```bash
pytest -q
```

## 项目结构

- `src/main.py` — 对话入口与各交互/请求函数
- `tests/test_main.py` — 单元测试（用 `monkeypatch` 隔离外部依赖）
- `conftest.py` — 将项目根目录加入 `sys.path`，便于导入 `src.main`
- `pyproject.toml` — 项目元数据与依赖
