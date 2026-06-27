from transformers import AutoTokenizer, AutoModelForCausalLM
import os
from openai import OpenAI
from zai import ZhipuAiClient
from langchain.embeddings.base import Embeddings

os.environ['DEEPSEEK_API_KEY'] = 'sk-9f218c6b75cf4616bcb1d8c4f161fe95'

client = ZhipuAiClient(api_key="83525d61e8ce4d828b5787663b55ae02.BIQuSIrjJataH4gn")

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
    tokenizer = AutoTokenizer.from_pretrained("./Qwen3.6-27B", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
                "./Qwen3.6-27B", 
                torch_dtype="auto",
                device_map="auto", 
                trust_remote_code=True
            ).eval()
    return model, tokenizer

def generate_answer(model, tokenizer, question):
    messages = [{"role": "user", "content": question}]
    text = tokenizer.apply_chat_template(
                messages, 
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True
            )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    generated_ids = model.generate(**model_inputs, max_new_tokens=32768)
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

    try:
        index = len(output_ids) - output_ids[::-1].index(151668)
    except ValueError:
        index = 0

    content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
    return content.strip()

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
    model, tokenizer = create_chat_model()
    output = generate_answer(model, tokenizer, "你好啊,千与千寻")
    print('-' * 50)
    print(output)