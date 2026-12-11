"""用官方 SDK 连本地模型。不需要 API key。"""

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8081/v1", api_key="not-needed")

models = client.models.list()
model_id = models.data[0].id
print("模型:", model_id, "上下文:", getattr(models.data[0], "meta", {}))

resp = client.chat.completions.create(
    model=model_id,
    messages=[{"role": "user", "content": "用一句话解释稀疏注意力。"}],
    max_tokens=128,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(resp.choices[0].message.content)
