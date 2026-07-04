import datetime
import os
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from langchain_classic.retrievers.parent_document_retriever import ParentDocumentRetriever
from langchain_classic.storage import LocalFileStore
from langchain_classic.storage._lc_store import create_kv_docstore
from langchain_milvus import BM25BuiltInFunction, Milvus
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from model import ZhipuAIEmbeddings, create_deepseek_client, generate_deepseek_answer
from vectors import (
    CHILD_CHUNK_OVERLAP,
    CHILD_CHUNK_SIZE,
    COLLECTION_NAME,
    ID_KEY,
    MILVUS_URI,
    PARENT_CHUNK_OVERLAP,
    PARENT_CHUNK_SIZE,
    PARENT_DOCSTORE_PATH,
)
from zhipuai import ZhipuAI


os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["DEEPSEEK_API_KEY"] = os.getenv(
    "DEEPSEEK_API_KEY",
    "sk-ae4ce4692b4349f2b78464cbcf7eea05",
)

app = FastAPI()

client_embedding = ZhipuAI(
    api_key=os.getenv(
        "ZHIPU_API_KEY",
        "83525d61e8ce4d828b5787663b55ae02.BIQuSIrjJataH4gn",
    )
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

embedding_model = ZhipuAIEmbeddings(client_embedding)
print("创建 Embedding 模型成功......")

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
            "index_type": "SPARSE_INVERTED_INDEX",
        },
    ],
    collection_name=COLLECTION_NAME,
    connection_args={"uri": MILVUS_URI},
)
print("创建 Milvus 连接成功......")

fs = LocalFileStore(PARENT_DOCSTORE_PATH)
store = create_kv_docstore(fs)
parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=PARENT_CHUNK_SIZE,
    chunk_overlap=PARENT_CHUNK_OVERLAP,
)
child_splitter = CharacterTextSplitter(
    chunk_size=CHILD_CHUNK_SIZE,
    chunk_overlap=CHILD_CHUNK_OVERLAP,
    separator="\n",
)
retriever = ParentDocumentRetriever(
    vectorstore=milvus_vectorstore,
    docstore=store,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
    id_key=ID_KEY,
    search_kwargs={
        "k": 10,
        "ranker_type": "rrf",
        "ranker_params": {"k": 100},
    },
)
print("创建 ParentDocumentRetriever 成功......")

client_llm = create_deepseek_client()
print("创建 DeepSeek 模型成功......")


def retrieve_parent_documents(query, parent_k=4):
    docs = retriever.invoke(query)
    return docs[:parent_k]


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


@app.post("/")
async def chatbot(request: Request):
    json_post_raw = await request.json()
    query = json_post_raw.get("question")

    if not query:
        return {
            "response": "请提供 question 字段。",
            "status": 400,
            "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

    recalled_parent_docs = retrieve_parent_documents(query)
    context = format_docs(recalled_parent_docs) if recalled_parent_docs else ""

    prompt = f"""
system: 你是一个可靠的医学助手。请优先依据数据库检索到的上下文回答问题；上下文不足时，可以结合通用医学知识给出谨慎建议，并提醒用户必要时就医。

User: 请利用 <context> 和 </context> 之间的检索信息回答 <question> 和 </question> 之间的问题。
如果检索信息为空或不足，请明确说明依据不足，不要编造不存在的来源或细节。

<context>
{context}
</context>

<question>
{query}
</question>
"""

    response = generate_deepseek_answer(client_llm, prompt)

    now = datetime.datetime.now()
    answer = {
        "response": response,
        "status": 200,
        "time": now.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return answer


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8103, workers=1)
