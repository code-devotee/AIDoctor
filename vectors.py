import json
import os
import shutil
import time
import uuid

from langchain.embeddings.base import Embeddings
from langchain_classic.retrievers.parent_document_retriever import ParentDocumentRetriever
from langchain_classic.storage import LocalFileStore
from langchain_classic.storage._lc_store import create_kv_docstore
from langchain_core.documents import Document
from langchain_milvus import BM25BuiltInFunction, Milvus
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from zhipuai import ZhipuAI
#from pymilvus import connections, utility


ZHIPU_API_KEY = os.getenv(
    "ZHIPU_API_KEY",
    "83525d61e8ce4d828b5787663b55ae02.BIQuSIrjJataH4gn",
)
MILVUS_URI = "./milvus_agent.db"
COLLECTION_NAME = "LangChainCollection"
PARENT_DOCSTORE_PATH = "./data/parent_docstore"

PARENT_CHUNK_SIZE = 800
PARENT_CHUNK_OVERLAP = 80
CHILD_CHUNK_SIZE = 160
CHILD_CHUNK_OVERLAP = 40
ID_KEY = "parent_id"
MAX_DOCUMENTS = 2000

client = ZhipuAI(api_key=ZHIPU_API_KEY)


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
            time.sleep(0.5)
        return embeddings

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class Milvus_vector:
    def __init__(self, client, uri=MILVUS_URI, docstore_path=PARENT_DOCSTORE_PATH):
        self.URI = uri
        self.docstore_path = docstore_path
        self.embeddings = ZhipuAIEmbeddings(client=client)

        self.dense_index = {
            "metric_type": "IP",
            "index_type": "IVF_FLAT",
        }
        self.sparse_index = {
            "metric_type": "BM25",
            "index_type": "SPARSE_INVERTED_INDEX",
        }

    def create_vector_store(self, drop_old):
        self.vectorstore = Milvus(
            embedding_function=self.embeddings,
            builtin_function=BM25BuiltInFunction(),
            index_params=[self.dense_index, self.sparse_index],
            vector_field=["dense", "sparse"],
            collection_name=COLLECTION_NAME,
            connection_args={"uri": self.URI},
            consistency_level="Bounded",
            drop_old=drop_old,
        )
        return self.vectorstore

    def create_parent_retriever(self, drop_old):
        vectorstore = self.create_vector_store(drop_old=drop_old)
        fs = LocalFileStore(self.docstore_path)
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

        return ParentDocumentRetriever(
            vectorstore=vectorstore,
            docstore=store,
            child_splitter=child_splitter,
            parent_splitter=parent_splitter,
            id_key=ID_KEY,
        )

    def add_documents(self, docs, drop_old=False):
        retriever = self.create_parent_retriever(drop_old=drop_old)
        retriever.add_documents(docs)
        print(f"已通过 ParentDocumentRetriever 写入原始文档数量: {len(docs)}")
        print(f"父文档 docstore 路径: {self.docstore_path}")
        print("Milvus 父文档检索向量库创建完成")
        return retriever.vectorstore

def prepare_document(file_path=None):
    file_path = file_path or ["./data/dialog.jsonl"]
    file_path1 = file_path[0]
    docs = []
    with open(file_path1, "r", encoding="utf-8") as f:
        for _, line in zip(range(MAX_DOCUMENTS), f):
            content = json.loads(line.strip())
            prompt = content["query"] + "\n" + content["response"]
            temp_doc = Document(
                page_content=prompt,
                metadata={"source_doc_id": str(uuid.uuid4())},
            )
            docs.append(temp_doc)

    return docs


if __name__ == "__main__":
    docs = prepare_document()
    print("预处理文档数据成功.....")
    milvus_vectorstore = Milvus_vector(client)
    print("创建 Milvus 连接成功......")
    vectorstore = milvus_vectorstore.add_documents(docs)
    print("Milvus 向量数据库创建完成.....")
