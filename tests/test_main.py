"""在不修改 main.py 的前提下，用 monkeypatch 隔离外部依赖来测试各函数。"""

import builtins
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

import main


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


def test_user_input_yields_growing_history(monkeypatch):
    """user_input 是生成器：逐轮追加 user 消息并 yield 同一个 history 列表。"""
    replies = iter(["hello", "world", "-1"])
    monkeypatch.setattr(builtins, "input", lambda *a, **k: next(replies))

    gen = main.user_input()
    first = next(gen)
    first_snapshot = list(first)  # yield 的是同一列表引用，先存副本
    assert first_snapshot == [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": "hello"},
    ]
    second = next(gen)
    assert second is first
    assert second == first_snapshot + [{"role": "user", "content": "world"}]
    with pytest.raises(StopIteration):
        next(gen)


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
        list(history)  # 真正驱动 user_input 生成器读取用户输入
        raise StopLoop

    monkeypatch.setattr(main, "chat_completions_create", consume)

    with pytest.raises(StopLoop):
        main.main()

    assert calls == [
        ("client", "sk-test", "https://api.deepseek.com"),
        ("stream", "CLIENT"),
        ("consume", "RESPONSE"),
    ]
