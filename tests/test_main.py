"""在不修改 main.py 的前提下，用 monkeypatch 隔离外部依赖来测试各函数。"""

import builtins
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import httpx2
import openai
import pytest

import src.main as main


def _load_test_samples():
    """按文件路径加载根目录的 test_.py，避免依赖 pytest 的 sys.path。"""
    path = Path(__file__).resolve().parent.parent / "test_.py"
    spec = importlib.util.spec_from_file_location("test_", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_chunk(content=None, reasoning_content=None, finish_reason=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            delta=SimpleNamespace(
                content=content,
                reasoning_content=reasoning_content,
            ),
            finish_reason=finish_reason,
        )]
    )


def test_user_input_returns_history(monkeypatch):
    """user_input 读入一条用户消息后返回含 system + user 的 history 列表。"""
    replies = iter(["hello", "-1"])
    monkeypatch.setattr(builtins, "input", lambda *a, **k: next(replies))

    history = main.user_input([
        {"role": "system", "content": "You are a helpful assistant"},
    ])

    assert history == [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": "hello"},
    ]

    # 输入 -1 时 break，函数无显式返回值，结果为 None
    assert main.user_input(history) is None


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


def test_chat_completions_create_appends_answer(capsys):
    """消费流式响应：先打印思考过程，再把 assistant 回答追加进 history。"""
    response = [
        _fake_chunk(content="", reasoning_content="思考中"),
        _fake_chunk(content="1 + 1 = 2。", finish_reason="stop"),
    ]
    history = [{"role": "system", "content": "You are a helpful assistant"}]

    main.chat_completions_create(response, history)

    out = capsys.readouterr().out
    assert "思考中" in out
    assert "[Answer:]" in out
    assert history[-1] == {"role": "assistant", "content": "1 + 1 = 2。"}


@pytest.mark.xfail(
    reason="main.py 第二段循环把 reasoning chunk 的 None 与字符串相加，且重复拼接首个 content chunk",
    strict=True,
)
def test_chat_completions_create_with_real_reasoning_stream():
    """用 test_.py 的真实流式样例时，理想情况下应得到完整回答。"""
    response = list(_load_test_samples().response)
    history = [{"role": "system", "content": "You are a helpful assistant"}]

    main.chat_completions_create(response, history)

    assert history[-1] == {"role": "assistant", "content": "1 + 1 = 2。"}


def test_response_stream_passes_deepseek_params():
    """response_stream 用 DeepSeek 参数、传入的 history 发起流式请求并返回响应。"""
    created = {}
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: created.update(kwargs) or "RESPONSE"
            )
        )
    )
    history = [{"role": "user", "content": "hi"}]

    result = main.response_stream(fake_client, history)

    assert result == "RESPONSE"
    assert created == {
        "model": "deepseek-flash",
        "messages": history,
        "stream": True,
        "reasoning_effort": "high",
        "extra_body": {"thinking": {"type": "enabled"}},
    }


def test_api_key_input_from_env(monkeypatch):
    """api_key_input 选择环境变量模式时读取 DEEPSEEK_API_KEY。"""
    monkeypatch.setattr(builtins, "input", lambda *a, **k: "2")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-from-env")
    assert main.api_key_input() == "sk-from-env"


def test_base_url_input_default(monkeypatch):
    """base_url_input 选择默认模式时返回 DeepSeek 地址。"""
    monkeypatch.setattr(builtins, "input", lambda *a, **k: "2")
    assert main.base_url_input() == "https://api.deepseek.com"


def test_main_loop_wires_functions(monkeypatch):
    """main() 串联凭据输入、建客户端、取流、消费响应。"""
    class StopLoop(Exception):
        pass

    replies = iter(["2", "2", "hi", "-1"])
    monkeypatch.setattr(builtins, "input", lambda *a, **k: next(replies))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")

    calls = []
    monkeypatch.setattr(main, "get_client", lambda k, u: calls.append(("client", k, u)) or "CLIENT")
    monkeypatch.setattr(main, "response_stream", lambda c, h: calls.append(("stream", c)) or "RESPONSE")

    def consume(response, history):
        calls.append(("consume", response))
        assert history[-1] == {"role": "user", "content": "hi"}
        raise StopLoop

    monkeypatch.setattr(main, "chat_completions_create", consume)

    with pytest.raises(StopLoop):
        main.main()

    assert calls == [
        ("client", "sk-test", "https://api.deepseek.com"),
        ("stream", "CLIENT"),
        ("consume", "RESPONSE"),
    ]


_REQUEST = httpx2.Request("POST", "https://api.deepseek.com")
_RESPONSE = httpx2.Response(401, request=_REQUEST)


def _raise(exc):
    def fail(*args, **kwargs):
        raise exc
    return fail


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (EOFError(), "输入已中断"),
        (KeyboardInterrupt(), "输入已中断"),
        (openai.APITimeoutError(_REQUEST), "请求超时"),
        (
            openai.AuthenticationError("bad key", response=_RESPONSE, body=None),
            "认证失败",
        ),
        (
            openai.RateLimitError("rate limit", response=_RESPONSE, body=None),
            "请求频率超限或额度不足",
        ),
        (
            openai.APIStatusError("server error", response=_RESPONSE, body=None),
            "API 返回错误（状态码 401）",
        ),
        (openai.APIConnectionError(request=_REQUEST), "API配置异常"),
        (openai.OpenAIError("missing"), "缺少凭据"),
        (ValueError("bad value"), "参数配置异常"),
    ],
)
def test_main_handles_exceptions(monkeypatch, capsys, raised, expected):
    """main() 对输入中断、参数与 API 异常给出友好提示，不抛原始 traceback。"""
    monkeypatch.setattr(builtins, "input", _raise(raised))

    assert main.main() is None
    assert expected in capsys.readouterr().out


def test_main_does_not_swallow_unknown_exceptions(monkeypatch):
    """未知异常继续向上抛出，交由入口统一处理，避免掩盖程序错误。"""
    monkeypatch.setattr(builtins, "input", _raise(RuntimeError("boom")))

    with pytest.raises(RuntimeError, match="boom"):
        main.main()


def test_chat_completions_create_handles_stream_error():
    """流式读取中途抛出连接异常时，打印提示且不追加残缺的 assistant 消息。"""
    def broken_stream():
        yield _fake_chunk(content="", reasoning_content="思考中")
        raise openai.APIConnectionError(request=_REQUEST)

    history = [{"role": "system", "content": "You are a helpful assistant"}]

    assert main.chat_completions_create(broken_stream(), history) is None
    assert len(history) == 1


def test_chat_completions_create_handles_malformed_chunk(capsys):
    """响应块缺少 choices 时，打印格式异常提示而不崩溃。"""
    history = [{"role": "system", "content": "You are a helpful assistant"}]

    assert main.chat_completions_create([SimpleNamespace(choices=[])], history) is None
    assert "响应流格式异常" in capsys.readouterr().out
    assert len(history) == 1
