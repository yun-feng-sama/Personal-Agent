import os
from openai import OpenAI
import openai


def chat_completions_create(response,history):
    try:
        history_content = ""
        print("[Thinking:]", end="",flush=True)
        for chunk in response:
            if not chunk.choices[0].delta.content:
                print(chunk.choices[0].delta.reasoning_content, end="", flush=True)
            else:
                print("\n[Answer:]", end="",flush=True)
                print(chunk.choices[0].delta.content, end="", flush=True)
                history_content += chunk.choices[0].delta.content
                break
        for chunk in response:
            if chunk.choices[0].finish_reason != "stop":
                    print(chunk.choices[0].delta.content, end="", flush=True)
                    history_content += chunk.choices[0].delta.content
        history.append({"role": "assistant", "content": history_content})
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

def get_client(api_key,base_url):
     client = OpenAI(
                 api_key=api_key,
                 base_url=base_url,
             )
     return client
def user_input():
    history = [
            {"role": "system", "content": "You are a helpful assistant"},
        ]
    while True:
            message = input("[User:]")
            if message == '-1':
                raise KeyboardInterrupt
            history.append({"role": "user", "content": message})
            yield history
def response_stream(client,history):
    response = client.chat.completions.create(
                model="deepseek-flash",
                messages=history,
                stream=True,
                reasoning_effort="high",
                extra_body={"thinking": {"type": "enabled"}},
            )
    return response
def api_key_input():
        ques=input("请选择API传入模式\n1.传入api_key\n2.使用环境变量API\n请选择:")
        if ques == "1":
            api_key = input("请输入API密钥: ")
        else:
            api_key = os.environ.get('DEEPSEEK_API_KEY')
        return api_key
def base_url_input():
    ques=input("请选择base_url传入模式\n1.传入base_url\n2.使用默认base_url(DeepSeek)\n请选择:")
    if ques == "1":
        base_url = input("请输入base_url: ")
    else:
        base_url="https://api.deepseek.com"
    return base_url
def main():
    try:
        api_key = api_key_input()
        base_url = base_url_input()
        client = get_client(api_key, base_url)
        print("欢迎使用DeepSeek对话机器人，输入-1退出")
        history_list = user_input()
        while True:
            history = next(history_list)
            response = response_stream(client, history)
            chat_completions_create(response, history)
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