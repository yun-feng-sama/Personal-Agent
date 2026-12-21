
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
        stream=False,
        reasoning_effort="high",
        extra_body={"thinking": {"type": "enabled"}},
    )
    print(f"DeepSeek: {response.choices[0].message.content}")
    history.append({"role": "assistant", "content": response.choices[0].message.content})