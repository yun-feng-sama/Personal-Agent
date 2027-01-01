"""
Personal Agent 命令行对话程序。
流程：选择配置（base_url / api_key / model）-> 创建 OpenAI 兼容客户端 ->
循环接收用户输入 -> 请求模型并按流式事件分别输出思考内容与回答正文 ->
若模型返回 run_cmd 函数调用，则在本地执行并把结果回传给模型，再次请求得到最终回复 ->
异常时 API 错误按状态码给出原因与解决方法。
"""
import os
import subprocess

from openai import OpenAI
import openai
import json
import platform

# 全局标志字典：用于记录 base_url 的传入模式（是否为自定义/本地 base_url）
flag = {}

# 全局设置字典：保存 stream / base_url / api_key / model 等运行配置
settings = {
    "stream": True,
}

# 系统提示词：设定 AI 的角色与运行环境
SYSTEM_PROMPT = f"You are a helpful assistant,Currently 1being executed under the {platform.system()} operating system."

# 工作区目录路径（当前脚本所在目录下的 workspace 文件夹）
WORKSPACE = os.path.dirname(os.path.abspath(__file__)) + "\\" + "workspace"

# 工具（函数调用）Schema 定义：声明可执行的 run_cmd 工具
TOOL_SCHEMA = [
    {"type": "function",
    "name": "run_cmd",
    "description": "执行指令",
    "parameters": {
        "type": "object",
        "properties": {
            "cmd": {"type": "string"}
        },
        "required": ["cmd"]
        }
    }
]

# DeepSeek API 常见错误码说明：状态码 -> (描述, 解决方法)
ERROR_HINTS = {
    400: ("格式错误", "请根据错误信息提示修改请求体"),
    401: ("认证失败", "请检查您的 API key 是否正确；如没有 API key，请先创建 API key"),
    402: ("余额不足", "请确认账户余额，并前往充值页面进行充值"),
    408: ("请求超时", "检查网络后重试，限制见对应接口的指南"),
    413: ("请求体过大", "减小文件大小，限制见对应接口的指南"),
    422: ("参数错误", "请根据错误信息提示修改相关参数"),
    429: ("请求速率达到上限", "请合理规划您的请求速率，模型限速详见限速与隔离"),
    500: ("服务器故障", "请等待后重试。若问题一直存在，请联系我们解决"),
    503: ("服务器繁忙", "请稍后重试您的请求"),
    504: ("网关超时", "稍后重试，或减小文件"),
}


def handle_api_status_error(e):
    """根据 API 错误状态码打印对应的原因与解决方法。"""
    status = e.status_code
    describe, solution = ERROR_HINTS.get(status, ("未知错误", "请根据错误信息排查"))
    print(f"\n[异常] 请求失败（{status} - {describe}）")
    print(f"原因：{e.message}")
    print(f"解决方法：{solution}")


def chat_completions_create(response, messages):
    """
    处理并输出非流式响应（流式响应由 consume_stream 处理）：
    从 response.output 中提取所有 message 类型的 output_text 文本并打印；
    异常时按错误码/异常类型给出提示。
    """
    try:
        # 非流式：从 response.output 中提取所有输出文本
        parts = []
        for item in response.output:
            if item.type == "message":
                for c in item.content:
                    if c.type == "output_text":
                        parts.append(c.text)
        print("".join(parts))
    except openai.APIStatusError as e:
        # 服务端返回错误状态码（400/401/402/... 等）
        handle_api_status_error(e)
    except openai.APITimeoutError as e:
        print(f"\n[异常] 流式响应超时：{e}")
    except openai.APIConnectionError as e:
        print("\n[异常] 流式响应连接中断，请检查网络或 base_url 配置。")
    except openai.OpenAIError as e:
        print(f"\n[异常] API 错误：{e}")
    except (IndexError, AttributeError, TypeError, ValueError) as e:
        print(f"\n[异常] 响应流格式异常：{e}")
    except Exception as e:
        print(f"\n[异常] 处理响应时发生未知错误：{e}")

def get_client(api_key, base_url):
    """根据 api_key 和 base_url 创建并返回 OpenAI 客户端实例。"""
    client = OpenAI(api_key=api_key, base_url=base_url)
    return client


def user_input():
    """
    用户输入生成器：
    - 初始化 messages，包含系统提示词。
    - 每次 yield 返回当前完整的 messages 列表（含最新用户输入）。
    - 输入 "-1" 时抛出 KeyboardInterrupt 以退出程序。
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
    ]
    while True:
        message = input("[User:]")
        if message == '-1':
            raise KeyboardInterrupt
        messages.append({"role": "user", "content": message})
        yield messages


def response_stream(client, messages):
    """
    向模型发送一次请求并返回响应对象（是否流式由 settings["stream"] 控制）。
    使用 Responses API，开启推理（reasoning）与 thinking，并传入工具 Schema。
    """
    response = client.responses.create(
        model=settings["model"],
        input=messages,
        stream=settings["stream"],
        reasoning={"effort": "high"},              # 推理强度设为 high
        extra_body={"thinking": {"type": "enabled"}},  # 开启 thinking 模式
        tools=TOOL_SCHEMA                          # 传入工具定义
    )
    return response


def api_key_input():
    """
    获取 API 密钥：
    - 若已使用自定义/本地 base_url，则必须手动输入 API 密钥。
    - 否则让用户选择：手动输入 或 从环境变量 DEEPSEEK_API_KEY 读取。
    """
    if flag["base_url_flag"]:
        api_key = input("请输入API密钥: ")
    else:
        ques = input("请选择API传入模式\n1.传入api_key\n2.使用环境变量API\n请选择:")
        if ques == "1":
            api_key = input("请输入API密钥: ")
        else:
            api_key = os.environ.get('DEEPSEEK_API_KEY')
    return api_key


def base_url_input():
    """
    获取 base_url：
    - 选项 1：手动输入
    - 选项 2：使用 LM Studio 本地地址
    - 选项 3：使用 DeepSeek 默认地址
    同时在 flag 中记录是否为自定义/本地 base_url。
    """
    ques = input("请选择base_url传入模式\n1.传入base_url\n2.使用LM Studio\n3.使用默认base_url(DeepSeek)\n请选择:")
    if ques == "1":
        base_url = input("请输入base_url: ")
        flag["base_url_flag"] = True
    elif ques == "2":
        base_url = "http://localhost:1234/v1"
        flag["base_url_flag"] = True
    else:
        base_url = "https://api.deepseek.com"
        flag["base_url_flag"] = False
    return base_url


def model_input():
    """
    选择模型：
    - 选项 1：deepseek-flash
    - 选项 2：minicpm5-2b
    - 选项 3：自定义模型名称
    """
    ques = input("请选择模型\n1.deepseek-flash\n2.minicpm5-2b\n3.自定义\n请选择:")
    if ques == "1":
        model = "deepseek-flash"
    elif ques == "2":
        model = "minicpm5-2b"
    else:
        model = input("请输入模型名称: ")
    return model

def consume_stream(response, messages):
    """
    遍历一次流式响应并输出：
    - 先打印 [AI:] 起始前缀；
    - response.reasoning_text.delta -> 首次打印 [思考] 前缀（只打一次），实时输出思考内容（不写入历史）；
    - response.output_text.delta    -> 若之前输出过思考则补打 [回答] 前缀，累积正文并实时打印；
    - response.output_item.done     -> 收集完成的 item，识别其中的 function_call；
    结束后仅把最终正文以 assistant 消息追加到 messages。
    返回 (output_items, function_calls)；各类异常在内部捕获并返回已收集到的结果。
    """
    history_content = ""
    output_items = []
    function_calls = []

    thinking_started = False   # 是否已打印 [思考] 前缀
    answer_started = False     # 是否已打印 [回答] 前缀

    try:
        print("[AI:]", end="", flush=True)

        for event in response:
            etype = getattr(event, "type", None)

            # 1) 思维链增量
            if etype == "response.reasoning_text.delta":
                if not thinking_started:
                    print("\n[思考] ", end="", flush=True)
                    thinking_started = True
                print(event.delta, end="", flush=True)

            # 2) 正文增量
            elif etype == "response.output_text.delta":
                if thinking_started and not answer_started:
                    print("\n[回答] ", end="", flush=True)
                    answer_started = True
                history_content += event.delta
                print(event.delta, end="", flush=True)

            # 3) 输出项完成，收集 item（含 function_call）
            elif etype == "response.output_item.done":
                item = event.item
                output_items.append(item)
                if getattr(item, "type", None) == "function_call":
                    function_calls.append(item)

        print()

        # 只把最终正文加入历史，思考内容不回传
        if history_content:
            messages.append({"role": "assistant", "content": history_content})

        return output_items, function_calls

    except openai.APIStatusError as e:
        handle_api_status_error(e)
        return output_items, function_calls
    except openai.APITimeoutError as e:
        print(f"\n[异常] 流式响应超时：{e}")
        return output_items, function_calls
    except openai.APIConnectionError as e:
        print("\n[异常] 流式响应连接中断，请检查网络或 base_url 配置。")
        return output_items, function_calls
    except openai.OpenAIError as e:
        print(f"\n[异常] API 错误：{e}")
        return output_items, function_calls
    except (IndexError, AttributeError, TypeError, ValueError) as e:
        print(f"\n[异常] 响应流格式异常：{e}")
        return output_items, function_calls
    except Exception as e:
        print(f"\n[异常] 处理响应时发生未知错误：{e}")
        return output_items, function_calls


def main():
    """
    主流程：
    1. 收集 base_url / api_key / model 配置（或直接使用 DeepSeek 默认配置）；
    2. 创建客户端；
    3. 循环接收用户输入，发送第一次请求，并用 consume_stream 遍历流式响应；
    4. 若模型返回函数调用（function_call），执行对应工具（run_cmd），
       把工具结果追加到 messages，再第二次请求模型生成最终回复；
    5. 对各类异常进行捕获：API 错误按状态码给出原因与解决方法。
    """
    try:
        while True:
            ctrl_2 = input("使用DeepSeek？(y/n)")
            if ctrl_2.lower() == "n":
                # 收集运行配置
                settings["base_url"] = base_url_input()
                settings["api_key"] = api_key_input()
                settings["model"] = model_input()
            elif ctrl_2.lower() == "y":
                settings["base_url"] = "https://api.deepseek.com"
                settings["api_key"] = os.environ.get('DEEPSEEK_API_KEY')
                settings["model"] = "deepseek-flash"
            else:
                print("请重新输入")
                continue
            break
        # 创建 OpenAI 客户端
        client = get_client(settings["api_key"], settings["base_url"])

        print(f"欢迎使用对话{settings['model']}，输入-1退出")

        # 获取用户输入生成器
        history_list = user_input()

        while True:
            # 获取当前对话历史（含最新用户输入）
            messages = next(history_list)

            # 第一次请求：发送请求并遍历流式响应（思考/回答分离输出，收集工具调用）
            response = response_stream(client, messages)
            output_items, calls = consume_stream(response, messages)

            if calls:
                # 只追加 function_call 项，assistant 正文已由 consume_stream 追加
                messages.extend(item.model_dump() for item in calls)

                for call in calls:
                    if call.name == "run_cmd":
                        cmd = json.loads(call.arguments)["cmd"]
                        out = run_cmd(cmd)
                        messages.append({
                            "type": "function_call_output",
                            "call_id": call.call_id,
                            "output": out,
                        })

                # 第二次请求：模型基于工具结果生成最终回复并输出
                final_response = response_stream(client, messages)
                consume_stream(final_response, messages)

    except (EOFError, KeyboardInterrupt):
        print("\n输入已中断，程序退出。")
    except openai.APIStatusError as e:
        # 服务端返回错误状态码，按错误码表给出原因与解决方法
        handle_api_status_error(e)
    except openai.APITimeoutError as e:
        print(f"请求超时：{e}")
    except openai.APIConnectionError as e:
        print("API连接异常，请检查网络或 base_url 配置。")
    except openai.OpenAIError as e:
        print("缺少凭据或 API 配置错误：请传入 api_key，或设置 DEEPSEEK_API_KEY 环境变量。")
    except (ValueError, TypeError) as e:
        print(f"参数配置异常：{e}")


def run_cmd(cmd:str) -> str:
    """
    本地命令执行函数：
    - 通过 shell 执行命令，返回 stdout/stderr/returncode；
    - 执行超时（30 秒）时返回错误提示，避免 Agent 被挂起的命令卡死。
    """
    try:
        result = subprocess.run(
            cmd,
            shell=True,  # 仅当确需 shell 特性时使用，并做输入审查
            capture_output=True,
            text=True,
            timeout=30,  # 核心：防止 Agent 被挂起的命令卡死
        )
        return f"stdout: {result.stdout}\nstderr: {result.stderr}\nreturncode: {result.returncode}"
    except subprocess.TimeoutExpired:
        return "Error: Command timed out after 30 seconds."

if __name__ == "__main__":
    try:
        # 程序入口菜单
        ctrl = input("1.对话\n2.敬请期待……\n请选择:")
        if ctrl == "1":
            main()
        elif ctrl == "2":
            print("敬请期待……")
    except (EOFError, KeyboardInterrupt):
        print("\n输入已中断，程序退出。")
    except Exception as e:
        print(f"发生未知异常：{e}")
