from transformers import AutoTokenizer, AutoModelForCausalLM
import os
from openai import OpenAI
from zhipuai import ZhipuAI
from langchain.embeddings.base import Embeddings

os.environ['DEEPSEEK_API_KEY'] = 'sk-ae4ce4692b4349f2b78464cbcf7eea05'
os.environ['DASHSCOPE_API_KEY'] = 'sk-ws-H.RYPRXME.2OVS.MEYCIQC7Yk_EvTs0Y6ubY4K7XCW3WbQ0F658u_K5rDpjvS7jdQIhAOWw1hwVDjh3nIMzPXSufmaMAGcPdN38Ol8JnjAmHPUG'

client = ZhipuAI(api_key="83525d61e8ce4d828b5787663b55ae02.BIQuSIrjJataH4gn")

class ZhipuAIEmbeddings(Embeddings):
    def __init__(self, client):
        self.client = client

    def embed_documents(self, texts):
        embeddings = []
        for text in texts:
            response = self.client.embeddings.create(
                            model="embedding-3",
                            input=[text],  
                        )
            embeddings.append(response.data[0].embedding)
        return embeddings
    
    def embed_query(self, text):
        return self.embed_documents([text])[0]

def create_chat_model():
    api_key = os.getenv("DASHSCOPE_API_KEY")
    client = OpenAI(
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    model_name = os.getenv("QWEN_MODEL", "qwen-plus")
    print("qwen api client created successfully.")
    return client, model_name

def generate_answer(client, model_name, question):
    response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": question}
                    ],
                    stream=False
    )
    return response.choices[0].message.content.strip()

def create_deepseek_client():
    deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
    client = OpenAI(
        api_key=deepseek_api_key, 
        base_url="https://api.deepseek.com/v1", 
        )
    return client

def generate_deepseek_answer(client, question):
    response = client.chat.completions.create(
                    model="deepseek-chat",
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": question}
                    ],
                    stream=False
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    client, model_name = create_chat_model()
    output = generate_answer(client, model_name, "你好啊,千与千寻")
    print('-' * 50)
    print(output)