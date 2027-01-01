# Personal Agent

基于 DeepSeek API（OpenAI 兼容接口）的命令行对话助手，支持流式输出、思考过程展示与本地命令工具调用。

## 功能

- 通过 OpenAI SDK 的 Responses API 调用模型（默认 `deepseek-flash`）
- 实时流式打印思考过程（`[思考]`）与最终回答（`[回答]`），仅把最终回答写入对话历史
- 支持工具调用：模型可调用 `run_cmd` 在本机执行 shell 命令，并把 `stdout` / `stderr` / `returncode` 回传给模型继续生成回答（单次执行 30 秒超时）
- 灵活的配置方式：快捷 DeepSeek 模式，或手动配置 `base_url` / `api_key` / 模型（支持 LM Studio 本地地址与自定义模型）
- 保留多轮对话历史，输入 `-1` 退出程序
- API 异常提示：按 DeepSeek 错误码（400/401/402/408/413/422/429/500/503/504）给出原因与解决方法，并处理超时、连接中断、响应流格式异常等情况

## 环境要求

- Python 3.10+
- DeepSeek API Key（也可在运行时手动输入）
- 如使用 LM Studio 等本地服务，需先启动本地 OpenAI 兼容服务（默认地址 `http://localhost:1234/v1`）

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

使用快捷 DeepSeek 模式或环境变量 API 模式时，需要设置 `DEEPSEEK_API_KEY`：

Windows PowerShell:

```powershell
$env:DEEPSEEK_API_KEY="你的 API Key"
```

macOS / Linux:

```bash
export DEEPSEEK_API_KEY="你的 API Key"
```

程序在以下两种情况下读取该环境变量：

- 在 `使用DeepSeek？(y/n)` 中输入 `y`（快捷模式）
- 选择 DeepSeek 默认地址后，API 传入模式选择 `2.使用环境变量API`

## 运行

```bash
python src/main.py
```

按提示操作：

1. 入口菜单：输入 `1` 进入对话（`2.敬请期待……` 为占位）。
2. 在 `使用DeepSeek？(y/n)` 中选择配置方式：
   - `y`：直接使用 DeepSeek 默认地址 `https://api.deepseek.com`、环境变量 `DEEPSEEK_API_KEY` 和模型 `deepseek-flash`。
   - `n`：依次选择
     - base_url：`1` 手动输入、`2` 使用 LM Studio（`http://localhost:1234/v1`）、`3` 使用 DeepSeek 默认地址；
     - API Key：自定义或 LM Studio 地址时必须手动输入（本地服务可填任意占位值）；DeepSeek 默认地址时可选 `1` 手动输入或 `2` 使用环境变量 `DEEPSEEK_API_KEY`；
     - 模型：`1` `deepseek-flash`、`2` `minicpm5-2b`、`3` 自定义模型名称。
3. 在 `[User:]` 提示符下输入消息并回车；输入 `-1` 退出程序。
4. 输出说明：以 `[AI:]` 开始输出，若模型返回思考内容会先显示 `[思考] ...`，随后显示 `[回答] ...`；若模型触发 `run_cmd` 工具调用，程序会在当前工作目录执行该命令并把结果回传给模型，再继续流式输出最终回答。

> 注意：`run_cmd` 会以当前用户权限通过 shell 执行模型给出的命令，请仅在可信环境中使用，并注意审查模型生成的命令。

## 错误提示

API 返回错误状态码时，程序会按 `src/main.py` 中的 `ERROR_HINTS` 输出状态码含义与解决方法，覆盖：

- 400 格式错误、401 认证失败、402 余额不足、408 请求超时、413 请求体过大
- 422 参数错误、429 请求速率达到上限、500 服务器故障、503 服务器繁忙、504 网关超时

超时、连接中断、响应流格式异常等也会给出对应提示。

## 测试

```bash
pytest -q
```

## 项目结构

- `src/main.py` — 程序入口：配置选择、Responses API 请求、流式输出（思考/回答）、`run_cmd` 工具调用与错误提示
- `tests/test_main.py` — 单元测试（用 `monkeypatch` 隔离外部依赖）
- `conftest.py` — 将项目根目录加入 `sys.path`，便于测试导入 `src.main`
- `pyproject.toml` — 项目元数据与依赖（`pytest` 位于 `dev` 可选依赖组）
- `requirements.lock` — `.venv` 中 `pip freeze` 生成的依赖锁定文件
