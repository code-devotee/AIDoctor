import os
import uvicorn
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import json
import requests
import datetime
from neo4j import GraphDatabase
from zhipuai import ZhipuAI
from langchain_milvus import Milvus, BM25BuiltInFunction
from vectors import get_redis_client, cache_set, cache_get
from model import ZhipuAIEmbeddings, create_deepseek_client, generate_deepseek_answer
from GraphDatabase.models import CypherResponse, ValidationResponse
import re

os.environ["TOKENIZERS_PARALLELISM"] = "false"
app = FastAPI()
os.environ['DEEPSEEK_API_KEY'] = 'sk-ae4ce4692b4349f2b78464cbcf7eea05'
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
client_embedding = ZhipuAI(api_key="83525d61e8ce4d828b5787663b55ae02.BIQuSIrjJataH4gn")

driver = GraphDatabase.driver(uri="neo4j://localhost:7687", auth=("neo4j", "12345678"), max_connection_lifetime=1000)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

embedding_model = ZhipuAIEmbeddings(client_embedding)
print("创建 Embedding 模型成功......")
URI = "http://localhost:19530"

milvus_vectorstore = Milvus(
    embedding_function=embedding_model,
    builtin_function=BM25BuiltInFunction(),
    vector_field=["dense", "sparse"],
    index_params=[
        {
            "metric_type": "IP",
            "index_type": "IVF_FLAT",
        },
        {
            "metric_type": "BM25",
            "index_type": "SPARSE_INVERTED_INDEX"
        }
    ],
    connection_args={"uri": URI},
)

retriever = milvus_vectorstore.as_retriever()
print("创建 Milvus 连接成功......")

client_llm = create_deepseek_client()
print("创建 DeepSeek V4 Pro成功......")

client_redis = get_redis_client()
print("创建 Redis 连接成功......")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

@app.post("/")
async def chatbot(request: Request):
    global milvus_vectorstore, retriever, rds
    json_post_raw = await request.json()
    json_post = json.dumps(json_post_raw)
    json_post_list = json.loads(json_post)
    query = json_post_list.get('question')
    if client_redis is None:
        print("client_redis, None, None")
    response_redis = cache_get(client_redis, query)

    if response_redis is not None:
        # redis 返回的字符串是以⼗六进制显示的, 需要按 utf-8 解码
        response = response_redis.decode('utf-8')
        now = datetime.datetime.now()
        time = now.strftime("%Y-%m-%d %H:%M:%S")
        answer = {
            "response": response,
            "status": 200,
            "time": time
        }
        print('REDIS HIT !!! ')
        return answer
    
    recall_milvus = milvus_vectorstore.similarity_search(
        query,
        k=10,
        ranker_type="rrf",
        ranker_params={"k": 100}
    )

    if recall_milvus:
        context = format_docs(recall_milvus)
    else:
        context = []
    print("======================milvus召回=========================")
    print(context)
    print("======================milvus召回=========================")

    res = ""
    data = {"natural_language_query": query}
    cypher_response = requests.post("http://127.0.0.1:8101/generate", json=data)

    if cypher_response.status_code == 200:
        cypher_response_data = cypher_response.json()
        cypher_query = cypher_response_data["cypher_query"]
        confidence = cypher_response_data["confidence"]
        is_valid = cypher_response_data["validated"]

        print(is_valid)
        if cypher_query is not None and float(confidence) >= 0.9 and is_valid == True:
            print("neo4j Cyhper 初步⽣成成功 !!!")
            data = {"cypher_query": cypher_query}
            cypher_valid = requests.post("http://127.0.0.1:8101/validate", json=data)

            if cypher_valid.status_code == 200:
                cypher_valid_data = cypher_valid.json()
                if cypher_valid_data["is_valid"] == True:
                    with driver.session() as session:
                        try:
                            cypher_query = extract_cypher(cypher_query)
                            print(cypher_query)
                            record = session.run(cypher_query)
                            result = list(map(lambda x: x[0], record))
                            res = ','.join(result)
                        except Exception as e:
                            print(e)
                            print("neo4j查询失败 !!")
                            res = ""

    else:
        print("⽣成Cypher查询失败 !!")
        pass

    print("======================neo4j召回=========================")
    print(res)
    print("======================neo4j召回=========================")

    context = context + "\n" + res

    SYSTEM_PROMPT = """
        System: 你是⼀个⾮常得⼒的医学助⼿, 你可以通过从数据库中检索出的信息找到问题的答案.
    """

    USER_PROMPT = f"""
        User: 利⽤介于<context>和</context>之间的从数据库中检索出的信息来回答问题, 具体的问题介
        于<question>和</question>之间. 如果提供的信息为空, 则按照你的经验知识来给出尽可能严谨准确的回答, 
        不知道的时候坦诚的承认不了解, 不要编造不真实的信息.
        <context>
        {context}
        </context>
        <question>
        {query}
        </question>
    """

    response = generate_deepseek_answer(client_llm, SYSTEM_PROMPT + USER_PROMPT.format(context, query))
    cache_set(client_redis, query, response)

    now = datetime.datetime.now()
    time = now.strftime("%Y-%m-%d %H:%M:%S")
    answer = {
        "response": response,
        "status": 200,
        "time": time
    }
    return answer

def extract_cypher(text: str) -> str:
    """
    从大模型返回文本中提取 ```cypher ... ``` 代码块。
    """
    if not isinstance(text, str):
        raise TypeError("text 必须是字符串")

    pattern = r"```(?:cypher)?\s*(.*?)```"
    match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)

    if not match:
        raise ValueError("没有找到 Cypher 代码块")

    cypher = match.group(1).strip()

    if not cypher:
        raise ValueError("提取到的 Cypher 为空")

    return cypher

if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8103, workers=1)


