"""针对 src/main.py 的单元测试：用 monkeypatch 隔离输入、模型请求与本地命令执行。"""

import builtins
import subprocess
from types import SimpleNamespace

import httpx2
import openai
import pytest

import src.main as main


_REQUEST = httpx2.Request("POST", "https://api.deepseek.com")


@pytest.fixture(autouse=True)
def _isolate_globals():
    """每个用例前后重置 main 模块中的全局状态，避免用例之间相互影响。"""
    flag_before = dict(main.flag)
    settings_before = dict(main.settings)
    main.flag.clear()
    main.settings.clear()
    main.settings["stream"] = True
    yield
    main.flag.clear()
    main.flag.update(flag_before)
    main.settings.clear()
    main.settings.update(settings_before)


def _response_with_status(code):
    return httpx2.Response(code, request=_REQUEST)


def _status_error(code=401, message="bad request"):
    return openai.APIStatusError(
        message,
        response=_response_with_status(code),
        body=None,
    )


def _raise(exc):
    def fail(*args, **kwargs):
        raise exc

    return fail


def _event(etype, **fields):
    return SimpleNamespace(type=etype, **fields)


def _reasoning_delta(text):
    return _event("response.reasoning_text.delta", delta=text)


def _text_delta(text):
    return _event("response.output_text.delta", delta=text)


def _item_done(item):
    return _event("response.output_item.done", item=item)


class _FakeItem:
    """模拟 Responses API 输出项，支持 model_dump。"""

    def __init__(self, item_type, **fields):
        self.type = item_type
        for key, value in fields.items():
            setattr(self, key, value)

    def model_dump(self):
        return dict(self.__dict__)


def _function_call(name="run_cmd", arguments='{"cmd": "echo hi"}', call_id="call_1"):
    return _FakeItem("function_call", name=name, arguments=arguments, call_id=call_id)


def _message_item(text):
    return _FakeItem(
        "message",
        content=[SimpleNamespace(type="output_text", text=text)],
    )


@pytest.mark.parametrize(
    ("code", "describe", "solution_hint"),
    [
        (400, "格式错误", "修改请求体"),
        (401, "认证失败", "API key"),
        (402, "余额不足", "充值"),
        (408, "请求超时", "检查网络"),
        (413, "请求体过大", "减小文件大小"),
        (422, "参数错误", "修改相关参数"),
        (429, "请求速率达到上限", "请求速率"),
        (500, "服务器故障", "等待后重试"),
        (503, "服务器繁忙", "稍后重试"),
        (504, "网关超时", "稍后重试"),
    ],
)
def test_handle_api_status_error_maps_known_codes(capsys, code, describe, solution_hint):
    """handle_api_status_error 按错误码表输出状态码含义、API 原因与解决方法。"""
    err = _status_error(code, "backend message")

    main.handle_api_status_error(err)

    out = capsys.readouterr().out
    assert f"请求失败（{code} - {describe}）" in out
    assert "原因：backend message" in out
    assert solution_hint in out


def test_handle_api_status_error_unknown_code(capsys):
    """未在错误码表中的状态码给出通用提示。"""
    main.handle_api_status_error(_status_error(418, "teapot"))

    out = capsys.readouterr().out
    assert "请求失败（418 - 未知错误）" in out
    assert "原因：teapot" in out
    assert "请根据错误信息排查" in out


def test_get_client_uses_given_credentials(monkeypatch):
    """get_client 把 api_key 与 base_url 原样传给 OpenAI 构造器。"""
    captured = {}

    class FakeOpenAI:
        def __init__(self, api_key, base_url):
            captured["api_key"] = api_key
            captured["base_url"] = base_url

    monkeypatch.setattr(main, "OpenAI", FakeOpenAI)
    client = main.get_client("sk-test", "https://api.deepseek.com")

    assert isinstance(client, FakeOpenAI)
    assert captured == {"api_key": "sk-test", "base_url": "https://api.deepseek.com"}


def test_user_input_yields_history_and_stops_on_dash_one(monkeypatch):
    """user_input 逐条 yield 对话历史，输入 -1 时抛出 KeyboardInterrupt。"""
    replies = iter(["hello", "world", "-1"])
    monkeypatch.setattr(builtins, "input", lambda *a, **k: next(replies))

    gen = main.user_input()
    first = next(gen)
    assert first == [
        {"role": "system", "content": main.SYSTEM_PROMPT},
        {"role": "user", "content": "hello"},
    ]

    second = next(gen)
    assert second is first
    assert second[-1] == {"role": "user", "content": "world"}

    with pytest.raises(KeyboardInterrupt):
        next(gen)


def test_response_stream_passes_responses_api_params(monkeypatch):
    """response_stream 用 Responses API、推理/思考参数与工具 Schema 发起请求。"""
    created = {}
    main.settings["model"] = "deepseek-flash"

    def fake_create(**kwargs):
        created.update(kwargs)
        return "RESPONSE"

    fake_client = SimpleNamespace(responses=SimpleNamespace(create=fake_create))
    history = [{"role": "user", "content": "hi"}]

    result = main.response_stream(fake_client, history)

    assert result == "RESPONSE"
    assert created == {
        "model": "deepseek-flash",
        "input": history,
        "stream": True,
        "reasoning": {"effort": "high"},
        "extra_body": {"thinking": {"type": "enabled"}},
        "tools": main.TOOL_SCHEMA,
    }


def test_api_key_input_custom_base_url_requires_manual_key(monkeypatch):
    """自定义/本地 base_url 模式下必须手动输入 API Key。"""
    main.flag["base_url_flag"] = True
    replies = iter(["sk-manual"])
    monkeypatch.setattr(builtins, "input", lambda *a, **k: next(replies))

    assert main.api_key_input() == "sk-manual"


def test_api_key_input_default_base_url_manual(monkeypatch):
    """默认 base_url 下选择手动模式时返回输入的 API Key。"""
    main.flag["base_url_flag"] = False
    replies = iter(["1", "sk-typed"])
    monkeypatch.setattr(builtins, "input", lambda *a, **k: next(replies))

    assert main.api_key_input() == "sk-typed"


def test_api_key_input_default_base_url_env(monkeypatch):
    """默认 base_url 下选择环境变量模式时读取 DEEPSEEK_API_KEY。"""
    main.flag["base_url_flag"] = False
    monkeypatch.setattr(builtins, "input", lambda *a, **k: "2")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-from-env")

    assert main.api_key_input() == "sk-from-env"


def test_api_key_input_env_missing_returns_none(monkeypatch):
    """环境变量模式但未设置 DEEPSEEK_API_KEY 时返回 None。"""
    main.flag["base_url_flag"] = False
    monkeypatch.setattr(builtins, "input", lambda *a, **k: "2")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    assert main.api_key_input() is None


def test_base_url_input_manual(monkeypatch):
    """base_url 选项 1 使用手动输入并标记为自定义地址。"""
    replies = iter(["1", "http://example.com/v1"])
    monkeypatch.setattr(builtins, "input", lambda *a, **k: next(replies))

    assert main.base_url_input() == "http://example.com/v1"
    assert main.flag["base_url_flag"] is True


def test_base_url_input_lm_studio(monkeypatch):
    """base_url 选项 2 返回 LM Studio 本地地址并标记为本地地址。"""
    monkeypatch.setattr(builtins, "input", lambda *a, **k: "2")

    assert main.base_url_input() == "http://localhost:1234/v1"
    assert main.flag["base_url_flag"] is True


@pytest.mark.parametrize("choice", ["3", "9"])
def test_base_url_input_default_deepseek(monkeypatch, choice):
    """base_url 选择默认项（或其他非 1/2 输入）时返回 DeepSeek 地址。"""
    monkeypatch.setattr(builtins, "input", lambda *a, **k: choice)

    assert main.base_url_input() == "https://api.deepseek.com"
    assert main.flag["base_url_flag"] is False


@pytest.mark.parametrize(
    ("choice", "expected"),
    [("1", "deepseek-flash"), ("2", "minicpm5-2b")],
)
def test_model_input_presets(monkeypatch, choice, expected):
    """模型选项 1/2 分别返回 deepseek-flash 与 minicpm5-2b。"""
    monkeypatch.setattr(builtins, "input", lambda *a, **k: choice)

    assert main.model_input() == expected


def test_model_input_custom(monkeypatch):
    """模型选项 3（或其他输入）继续询问自定义模型名称。"""
    replies = iter(["3", "my-model"])
    monkeypatch.setattr(builtins, "input", lambda *a, **k: next(replies))

    assert main.model_input() == "my-model"


def test_consume_stream_separates_thinking_and_answer(capsys):
    """流式响应分别打印思考与回答，且只把最终回答追加到历史。"""
    answer_item = _message_item("1 + 1 = 2。")
    events = [
        _reasoning_delta("先思考"),
        _reasoning_delta("一下"),
        _text_delta("1 + 1 "),
        _text_delta("= 2。"),
        _item_done(answer_item),
    ]
    messages = [{"role": "user", "content": "1+1=?"}]

    output_items, function_calls = main.consume_stream(iter(events), messages)

    out = capsys.readouterr().out
    assert "[AI:]" in out
    assert out.count("[思考]") == 1
    assert out.count("[回答]") == 1
    assert "先思考一下" in out
    assert "1 + 1 = 2。" in out
    assert messages == [
        {"role": "user", "content": "1+1=?"},
        {"role": "assistant", "content": "1 + 1 = 2。"},
    ]
    assert output_items == [answer_item]
    assert function_calls == []


def test_consume_stream_answer_without_thinking(capsys):
    """没有思考事件时不打印 [思考]/[回答] 前缀，仅输出正文并写入历史。"""
    messages = []

    output_items, function_calls = main.consume_stream(
        iter([_text_delta("你好"), _text_delta("！")]),
        messages,
    )

    out = capsys.readouterr().out
    assert "[AI:]" in out
    assert "[思考]" not in out
    assert "[回答]" not in out
    assert messages == [{"role": "assistant", "content": "你好！"}]
    assert output_items == []
    assert function_calls == []


def test_consume_stream_collects_output_items_and_function_calls(capsys):
    """response.output_item.done 事件中的 item 全部收集，function_call 单独返回。"""
    message_item = _message_item("查询中")
    call = _function_call(arguments='{"cmd": "dir"}', call_id="call_42")
    other_item = _FakeItem("reasoning", summary="...")
    events = [
        _reasoning_delta("思考"),
        _text_delta("查询中"),
        _item_done(message_item),
        _item_done(call),
        _item_done(other_item),
    ]
    messages = []

    output_items, function_calls = main.consume_stream(iter(events), messages)

    assert output_items == [message_item, call, other_item]
    assert function_calls == [call]
    assert function_calls[0].name == "run_cmd"
    assert function_calls[0].call_id == "call_42"
    assert messages == [{"role": "assistant", "content": "查询中"}]


def test_consume_stream_does_not_append_empty_answer(capsys):
    """只有工具调用、没有正文时不会追加空的 assistant 消息。"""
    call = _function_call()
    messages = []

    output_items, function_calls = main.consume_stream(
        iter([_item_done(call)]),
        messages,
    )

    assert messages == []
    assert output_items == [call]
    assert function_calls == [call]


@pytest.mark.parametrize(
    ("error_factory", "expected_text"),
    [
        pytest.param(lambda: _status_error(401, "invalid key"), "认证失败", id="api-status"),
        pytest.param(lambda: openai.APITimeoutError(_REQUEST), "流式响应超时", id="timeout"),
        pytest.param(
            lambda: openai.APIConnectionError(request=_REQUEST),
            "流式响应连接中断",
            id="connection",
        ),
        pytest.param(lambda: openai.OpenAIError("sdk boom"), "API 错误：sdk boom", id="sdk"),
        pytest.param(lambda: ValueError("bad event"), "响应流格式异常", id="format"),
        pytest.param(lambda: RuntimeError("unexpected"), "处理响应时发生未知错误：unexpected", id="unknown"),
    ],
)
def test_consume_stream_handles_errors(capsys, error_factory, expected_text):
    """流式读取抛出的各类异常都被捕获并提示，不写入半截回答。"""
    error = error_factory()

    def broken_stream():
        yield _text_delta("部分回答")
        raise error

    messages = []

    output_items, function_calls = main.consume_stream(broken_stream(), messages)

    out = capsys.readouterr().out
    assert expected_text in out
    if isinstance(error, openai.APIStatusError):
        assert "解决方法：" in out
    assert output_items == []
    assert function_calls == []
    assert messages == []


def test_consume_stream_handles_malformed_event(capsys):
    """事件缺少必要字段时给出响应流格式异常提示。"""
    messages = []

    output_items, function_calls = main.consume_stream(
        iter([_event("response.output_text.delta")]),
        messages,
    )

    assert "响应流格式异常" in capsys.readouterr().out
    assert messages == []
    assert output_items == []
    assert function_calls == []


def test_chat_completions_create_prints_non_stream_text(capsys):
    """非流式处理：拼接所有 output_text 文本并忽略非 message/其他类型内容。"""
    response = SimpleNamespace(
        output=[
            _FakeItem(
                "message",
                content=[
                    SimpleNamespace(type="output_text", text="你好"),
                    SimpleNamespace(type="reasoning_text", text="忽略"),
                    SimpleNamespace(type="output_text", text="，世界"),
                ],
            ),
            _FakeItem("function_call", name="run_cmd"),
            _FakeItem(
                "message",
                content=[SimpleNamespace(type="output_text", text="！")],
            ),
        ]
    )
    messages = []

    main.chat_completions_create(response, messages)

    assert capsys.readouterr().out == "你好，世界！\n"
    assert messages == []


class _ExplodingResponse:
    def __init__(self, error):
        self._error = error

    @property
    def output(self):
        raise self._error


@pytest.mark.parametrize(
    ("error_factory", "expected_text"),
    [
        pytest.param(lambda: _status_error(402, "no balance"), "余额不足", id="api-status"),
        pytest.param(lambda: openai.APITimeoutError(_REQUEST), "流式响应超时", id="timeout"),
        pytest.param(
            lambda: openai.APIConnectionError(request=_REQUEST),
            "流式响应连接中断",
            id="connection",
        ),
        pytest.param(lambda: openai.OpenAIError("sdk boom"), "API 错误：sdk boom", id="sdk"),
        pytest.param(lambda: ValueError("bad response"), "响应流格式异常", id="format"),
        pytest.param(lambda: RuntimeError("unexpected"), "处理响应时发生未知错误：unexpected", id="unknown"),
    ],
)
def test_chat_completions_create_handles_errors(capsys, error_factory, expected_text):
    """非流式处理遇到 API 或响应格式异常时给出提示。"""
    response = _ExplodingResponse(error_factory())

    main.chat_completions_create(response, [])

    out = capsys.readouterr().out
    assert expected_text in out
    if isinstance(response._error, openai.APIStatusError):
        assert "解决方法：" in out


def test_run_cmd_returns_stdout_stderr_returncode(monkeypatch):
    """run_cmd 通过 shell 执行命令并格式化输出结果。"""
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured.update(kwargs)
        return SimpleNamespace(stdout="hello\n", stderr="", returncode=0)

    monkeypatch.setattr(main.subprocess, "run", fake_run)

    result = main.run_cmd("echo hello")

    assert result == "stdout: hello\n\nstderr: \nreturncode: 0"
    assert captured == {
        "cmd": "echo hello",
        "shell": True,
        "capture_output": True,
        "text": True,
        "timeout": 30,
    }


def test_run_cmd_timeout_returns_error(monkeypatch):
    """命令超时返回固定错误提示。"""

    def fake_run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])

    monkeypatch.setattr(main.subprocess, "run", fake_run)

    assert main.run_cmd("sleep 60") == "Error: Command timed out after 30 seconds."


def test_main_quick_deepseek_mode(monkeypatch, capsys):
    """输入 y 时使用 DeepSeek 默认配置，并把用户输入交给请求/流式处理。"""
    replies = iter(["y", "hi"])
    monkeypatch.setattr(builtins, "input", lambda *a, **k: next(replies))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-env")

    class StopLoop(Exception):
        pass

    calls = []

    monkeypatch.setattr(
        main,
        "get_client",
        lambda k, u: calls.append(("client", k, u)) or "CLIENT",
    )

    def fake_stream(client, messages):
        calls.append(("stream", client, messages[-1]["content"]))
        return "RESPONSE"

    monkeypatch.setattr(main, "response_stream", fake_stream)

    def fake_consume(response, messages):
        calls.append(("consume", response, messages[-1]["content"]))
        raise StopLoop

    monkeypatch.setattr(main, "consume_stream", fake_consume)

    with pytest.raises(StopLoop):
        main.main()

    assert calls == [
        ("client", "sk-env", "https://api.deepseek.com"),
        ("stream", "CLIENT", "hi"),
        ("consume", "RESPONSE", "hi"),
    ]
    assert main.settings["base_url"] == "https://api.deepseek.com"
    assert main.settings["api_key"] == "sk-env"
    assert main.settings["model"] == "deepseek-flash"
    assert "欢迎使用对话deepseek-flash" in capsys.readouterr().out


def test_main_custom_config_with_manual_base_url(monkeypatch):
    """输入 n 走完整配置流程：手动 base_url、手动 API Key、自定义模型。"""
    replies = iter([
        "n",
        "1",
        "http://localhost:8000/v1",
        "sk-local",
        "3",
        "custom-model",
        "hello",
    ])
    monkeypatch.setattr(builtins, "input", lambda *a, **k: next(replies))

    class StopLoop(Exception):
        pass

    captured = {}

    def fake_get_client(api_key, base_url):
        captured["api_key"] = api_key
        captured["base_url"] = base_url
        return "CLIENT"

    monkeypatch.setattr(main, "get_client", fake_get_client)
    monkeypatch.setattr(main, "response_stream", lambda client, messages: "RESPONSE")

    def fake_consume(response, messages):
        captured["user_message"] = messages[-1]
        raise StopLoop

    monkeypatch.setattr(main, "consume_stream", fake_consume)

    with pytest.raises(StopLoop):
        main.main()

    assert captured == {
        "api_key": "sk-local",
        "base_url": "http://localhost:8000/v1",
        "user_message": {"role": "user", "content": "hello"},
    }
    assert main.settings["model"] == "custom-model"
    assert main.flag["base_url_flag"] is True


def test_main_custom_config_with_default_base_url_and_env_key(monkeypatch):
    """输入 n 后选择默认 base_url、环境变量 API Key 与预设模型。"""
    replies = iter(["n", "3", "2", "2", "hi"])
    monkeypatch.setattr(builtins, "input", lambda *a, **k: next(replies))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-env")

    class StopLoop(Exception):
        pass

    captured = {}

    def fake_get_client(api_key, base_url):
        captured["api_key"] = api_key
        captured["base_url"] = base_url
        return "CLIENT"

    monkeypatch.setattr(main, "get_client", fake_get_client)
    monkeypatch.setattr(main, "response_stream", lambda client, messages: "RESPONSE")
    monkeypatch.setattr(main, "consume_stream", _raise(StopLoop()))

    with pytest.raises(StopLoop):
        main.main()

    assert captured == {
        "api_key": "sk-env",
        "base_url": "https://api.deepseek.com",
    }
    assert main.settings["model"] == "minicpm5-2b"
    assert main.flag["base_url_flag"] is False


def test_main_reprompts_on_invalid_mode_choice(monkeypatch, capsys):
    """使用DeepSeek？输入非 y/n 时提示重新输入并继续询问。"""
    replies = iter(["maybe", "y", "hi"])
    monkeypatch.setattr(builtins, "input", lambda *a, **k: next(replies))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-env")

    class StopLoop(Exception):
        pass

    monkeypatch.setattr(main, "get_client", lambda k, u: "CLIENT")
    monkeypatch.setattr(main, "response_stream", lambda client, messages: "RESPONSE")
    monkeypatch.setattr(main, "consume_stream", _raise(StopLoop()))

    with pytest.raises(StopLoop):
        main.main()

    assert "请重新输入" in capsys.readouterr().out
    assert main.settings["model"] == "deepseek-flash"


def test_main_single_request_without_tool_calls_and_exit(monkeypatch, capsys):
    """无工具调用时只请求一次；后续输入 -1 触发 KeyboardInterrupt 并正常退出。"""
    replies = iter(["y", "hi", "-1"])
    monkeypatch.setattr(builtins, "input", lambda *a, **k: next(replies))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-env")

    streams = []
    monkeypatch.setattr(main, "get_client", lambda k, u: "CLIENT")
    monkeypatch.setattr(
        main,
        "response_stream",
        lambda client, messages: streams.append(client) or "RESPONSE",
    )
    monkeypatch.setattr(main, "consume_stream", lambda response, messages: ([], []))

    assert main.main() is None
    assert streams == ["CLIENT"]
    assert "输入已中断，程序退出。" in capsys.readouterr().out


def test_main_executes_run_cmd_and_requests_final_answer(monkeypatch, capsys):
    """模型返回 run_cmd 函数调用时执行命令、回传结果并第二次请求生成最终回复。"""
    replies = iter(["y", "北京天气", "-1"])
    monkeypatch.setattr(builtins, "input", lambda *a, **k: next(replies))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-env")

    call = _function_call(arguments='{"cmd": "echo 已执行"}', call_id="call_123")
    responses = iter(["FIRST", "FINAL"])
    stream_histories = []
    ran_cmds = []

    def fake_stream(client, messages):
        stream_histories.append(messages.copy())
        return next(responses)

    def fake_consume(response, messages):
        return ([call], [call]) if response == "FIRST" else ([], [])

    monkeypatch.setattr(main, "get_client", lambda k, u: "CLIENT")
    monkeypatch.setattr(main, "response_stream", fake_stream)
    monkeypatch.setattr(main, "consume_stream", fake_consume)
    monkeypatch.setattr(
        main,
        "run_cmd",
        lambda cmd: ran_cmds.append(cmd) or f"ran: {cmd}",
    )

    assert main.main() is None

    assert ran_cmds == ["echo 已执行"]
    assert stream_histories[0] == [
        {"role": "system", "content": main.SYSTEM_PROMPT},
        {"role": "user", "content": "北京天气"},
    ]
    second_messages = stream_histories[1]
    assert {
        "type": "function_call",
        "name": "run_cmd",
        "arguments": '{"cmd": "echo 已执行"}',
        "call_id": "call_123",
    } in second_messages
    assert {
        "type": "function_call_output",
        "call_id": "call_123",
        "output": "ran: echo 已执行",
    } in second_messages
    assert "输入已中断，程序退出。" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("error_factory", "expected"),
    [
        pytest.param(lambda: EOFError(), "输入已中断", id="eof"),
        pytest.param(lambda: KeyboardInterrupt(), "输入已中断", id="keyboard-interrupt"),
        pytest.param(lambda: _status_error(400, "bad body"), "格式错误", id="400"),
        pytest.param(lambda: _status_error(401, "bad key"), "认证失败", id="401"),
        pytest.param(lambda: _status_error(402, "no balance"), "余额不足", id="402"),
        pytest.param(lambda: _status_error(429, "slow down"), "请求速率达到上限", id="429"),
        pytest.param(lambda: _status_error(500, "boom"), "服务器故障", id="500"),
        pytest.param(
            lambda: openai.AuthenticationError(
                "bad key", response=_response_with_status(401), body=None
            ),
            "认证失败",
            id="authentication-error",
        ),
        pytest.param(
            lambda: openai.RateLimitError(
                "slow down", response=_response_with_status(429), body=None
            ),
            "请求速率达到上限",
            id="rate-limit-error",
        ),
        pytest.param(lambda: openai.APITimeoutError(_REQUEST), "请求超时", id="timeout"),
        pytest.param(
            lambda: openai.APIConnectionError(request=_REQUEST),
            "API连接异常",
            id="connection",
        ),
        pytest.param(lambda: openai.OpenAIError("missing"), "缺少凭据", id="openai-error"),
        pytest.param(lambda: ValueError("bad"), "参数配置异常", id="value-error"),
        pytest.param(lambda: TypeError("bad type"), "参数配置异常", id="type-error"),
    ],
)
def test_main_handles_exceptions(monkeypatch, capsys, error_factory, expected):
    """main() 对输入中断、参数与 API 异常给出友好提示，不抛原始 traceback。"""
    monkeypatch.setattr(builtins, "input", _raise(error_factory()))

    assert main.main() is None
    out = capsys.readouterr().out
    assert expected in out


def test_main_does_not_swallow_unknown_exceptions(monkeypatch):
    """未知异常继续向上抛出，交由入口统一处理，避免掩盖程序错误。"""
    monkeypatch.setattr(builtins, "input", _raise(RuntimeError("boom")))

    with pytest.raises(RuntimeError, match="boom"):
        main.main()
