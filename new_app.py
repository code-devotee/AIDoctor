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
# 导⼊新的 redis ⼯具类
from new_redis import redis_manager
from model import ZhipuAIEmbeddings, create_deepseek_client, generate_deepseek_answer

os.environ["TOKENIZERS_PARALLELISM"] = "false"
app = FastAPI()
os.environ['DEEPSEEK_API_KEY'] = "sk-ae4ce4692b4349f2b78464cbcf7eea05"
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
client_embedding = ZhipuAI(api_key="83525d61e8ce4d828b5787663b55ae02.BIQuSIrjJataH4gn")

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
        {"metric_type": "IP", "index_type": "IVF_FLAT"},
        {"metric_type": "BM25", "index_type": "SPARSE_INVERTED_INDEX"}
    ],
    connection_args={"uri": URI},
)
retriever = milvus_vectorstore.as_retriever()
print("创建 Milvus 连接成功......")

client_llm = create_deepseek_client()
print("创建 DeepSeek 成功......")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def perform_rag_and_llm(query: str) -> str:
    global milvus_vectorstore, retriever
    recall_milvus = milvus_vectorstore.similarity_search(
        query,
        k=10,
        ranker_type="rrf",
        ranker_params={"k": 100}
    )
    context = format_docs(recall_milvus) if recall_milvus else ""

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
    response = generate_deepseek_answer(client_llm, SYSTEM_PROMPT + USER_PROMPT)
    return response

@app.post("/")
async def chatbot(request: Request):
    try:
        json_post_raw = await request.json()
        # 处理可能的双重编码问题
        if isinstance(json_post_raw, str):
            json_post_list = json.loads(json_post_raw)
        else:
            json_post_list = json_post_raw
        query = json_post_list.get('question')
        if not query:
            return {"status": 400, "error": "Question is required"}
        compute_callback = lambda: perform_rag_and_llm(query)
        response = redis_manager.get_or_compute(query, compute_callback)
        now = datetime.datetime.now()
        time_str = now.strftime("%Y-%m-%d %H:%M:%S")
        return {
            "response": response,
            "status": 200,
            "time": time_str
        }
    except Exception as e:
        print(f"Server Error: {e}")
        return {"status": 500, "error": str(e)} 
    
if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8103, workers=1)

