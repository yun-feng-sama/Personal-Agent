import os
from openai import OpenAI
import openai
import json

dir={}  
settings = {"stream":False}
SYSTEM_PROMPT = "You are a helpful assistant"
WORKSPACE = os.path.dirname(os.path.abspath(__file__))+"\\"+"workspace"
TOOL_SCHEMA = [{
        "type": "function",
        "name": "get_weather",
        "description": "查询指定城市当前的实时天气",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"}
            },
            "required": ["city"]
        }
    }]

WEATHER_CODES = {
    '北京':'晴',
    '上海':'多云',
    '广州':'阴',
    '深圳':'雨',
    '成都':'雪',
    '杭州':'晴',
    '南京':'多云',
    '武汉':'阴',
    '西安':'雨',
    '重庆':'雪',
}
def chat_completions_create(response,messages):
    if settings["stream"]:
        try:
            history_content = ""
            print("[AI:]", end="",flush=True)
            for event in response:
                if event.type == "response.output_text.delta":
                    history_content += event.delta
                    print(event.delta, end="")
            messages.append({"role": "assistant", "content": history_content})
            print()
        except openai.APITimeoutError as e:
            print(f"\n[异常] 流式响应超时：{e}")
        except openai.APIConnectionError as e:
            print("\n[异常] 流式响应连接中断，请检查网络或 base_url 配置。")
        except openai.APIStatusError as e:
            print(f"\n[异常] API 返回错误（状态码 {e.status_code}）：{e.message}")
        except openai.OpenAIError as e:
            print(f"\n[异常] API 错误：{e}")
        except (IndexError, AttributeError, TypeError, ValueError) as e:
            print(f"\n[异常] 响应流格式异常：{e}")
        except Exception as e:
            print(f"\n[异常] 处理响应时发生未知错误：{e}")
    else:
        parts = []
        for item in response.output:
            if item.type == "message":
                for c in item.content:
                    if c.type == "output_text":
                        parts.append(c.text)
        print("".join(parts))

def get_client(api_key,base_url):
     client = OpenAI(api_key=api_key,base_url=base_url,)
     return client
def user_input():
    messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]
    while True:
            message = input("[User:]")
            if message == '-1':
                raise KeyboardInterrupt
            messages.append({"role": "user", "content": message})
            yield messages
def response_stream(client,messages):
    response = client.responses.create(
                model=settings["model"],
                input=messages,
                stream=settings["stream"],
                reasoning={"effort": "high"},
                extra_body={"thinking": {"type": "enabled"}},
                tools=TOOL_SCHEMA
            )
    return response
def api_key_input():
        if dir["base_url_flag"]:
            api_key = input("请输入API密钥: ")
        else:
            ques=input("请选择API传入模式\n1.传入api_key\n2.使用环境变量API\n请选择:")
            if ques == "1":
                api_key = input("请输入API密钥: ")
            else:
                api_key = os.environ.get('DEEPSEEK_API_KEY')
        return api_key
def base_url_input():
    ques=input("请选择base_url传入模式\n1.传入base_url\n2.使用LM Studio\n3.使用默认base_url(DeepSeek)\n请选择:")
    if ques == "1":
        base_url = input("请输入base_url: ")
        dir["base_url_flag"] = True
    elif ques == "2":
        base_url = "http://localhost:1234/v1"
        dir["base_url_flag"] = True
    else:
        base_url="https://api.deepseek.com"
        dir["base_url_flag"] = False
    return base_url
def model_input():
    ques=input("请选择模型\n1.deepseek-flash\n2.minicpm5-2b\n3.自定义\n请选择:")
    if ques == "1":
        model = "deepseek-flash"
    elif ques == "2":
        model = "minicpm5-2b"
    else:
        model = input("请输入模型名称: ")
    return model
def main():
    try:
        settings["base_url"] = base_url_input()
        settings["api_key"] = api_key_input()
        settings["model"] = model_input()
        client = get_client(settings["api_key"], settings["base_url"])
        print(f"欢迎使用对话{settings['model']}，输入-1退出")
        history_list = user_input()
        while True:
            messages = next(history_list)
            response = response_stream(client, messages)
            calls = [item for item in response.output if item.type == "function_call"]
            if calls:
                messages.extend(response.output)
                for call in calls:
                    if call.name == "get_weather":
                        city = json.loads(call.arguments)["city"]
                        weather_info = get_weather(city)
                        messages.append({"type": "function_call_output", "call_id": call.call_id, "output": weather_info})
            final_response = response_stream(client, messages)
            chat_completions_create(final_response, messages)
    except (EOFError, KeyboardInterrupt):
        print("\n输入已中断，程序退出。")
    except openai.APITimeoutError as e:
        print(f"请求超时：{e}")
    except openai.AuthenticationError as e:
        print(f"认证失败，请检查 api_key：{e}")
    except openai.RateLimitError as e:
        print(f"请求频率超限或额度不足：{e}")
    except openai.APIStatusError as e:
        print(f"API 返回错误（状态码 {e.status_code}）：{e.message}")
    except openai.APIConnectionError as e:
        print('API配置异常')
    except openai.OpenAIError as e:
        print("缺少凭据。请传入 api_key、workload_identity、admin_api_key，或设置 OPENAI_API_KEY 或 OPENAI_ADMIN_KEY 环境变量。")
    except (ValueError, TypeError) as e:
        print(f"参数配置异常：{e}")
def get_weather(city):
    return "当前"+city+"的天气是"+WEATHER_CODES[city]

if __name__ == "__main__":
    try:
        ctrl=input("1.对话\n2.敬请期待……\n请选择:")
        if ctrl=="1":
            main()
        elif ctrl=="2":
            print("敬请期待……")
    except (EOFError, KeyboardInterrupt):
        print("\n输入已中断，程序退出。")
    except Exception as e:
        print(f"发生未知异常：{e}")