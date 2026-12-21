
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get('DEEPSEEK_API_KEY'),
    base_url="https://api.deepseek.com",
)

history = [
    {"role": "system", "content": "You are a helpful assistant"},
]

while True:
    message = input("User(-1 exit): ")
    if message == '-1':
        break
    history.append({"role": "user", "content": message})
    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=history,
        stream=True,
        reasoning_effort="high",
        extra_body={"thinking": {"type": "enabled"}},
    )


    
    history_content = ""
    history_reasoning = ""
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