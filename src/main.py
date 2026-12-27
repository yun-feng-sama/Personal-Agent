import os
from openai import OpenAI
import openai


def chat_completions_create(response,history):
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

def get_client(api_key,base_url):
     client = OpenAI(
                 api_key=api_key,
                 base_url=base_url,
             )
     return client
def user_input(history):
    while True:
            message = input("[User:]")
            if message == '-1':
                break
            history.append({"role": "user", "content": message})
            return history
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
        history = [
            {"role": "system", "content": "You are a helpful assistant"},
        ]
        while True:
            history=user_input(history)
            response=response_stream(client,history)
            chat_completions_create(response,history)
    except openai.APIConnectionError as e:
        print('API配置异常')
    except openai.OpenAIError as e:
        print("缺少凭据。请传入 api_key、workload_identity、admin_api_key，或设置 OPENAI_API_KEY 或 OPENAI_ADMIN_KEY 环境变量。")


if __name__ == "__main__":
    ctrl=input("1.对话\n2.敬请期待……\n请选择:")
    if ctrl=="1":
        main()
    elif ctrl=="2":
        print("敬请期待……")