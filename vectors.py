from tqdm import tqdm
import json
import uuid
import time
import pandas as pd
from zhipuai import ZhipuAI
from langchain.embeddings.base import Embeddings
from langchain_core.documents import Document
from langchain_milvus import Milvus, BM25BuiltInFunction
# from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.retrievers import ParentDocumentRetriever
# from langchain.storage import InMemoryStore
from langchain_core.stores import InMemoryStore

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
            time.sleep(0.2)
        return embeddings

    def embed_query(self, text):
        return self.embed_documents([text])[0]
    
class Milvus_vector():
    def __init__(self, client, uri="./milvus_agent.db"):
        self.URI = uri
        self.embeddings = ZhipuAIEmbeddings(client=client)
        # 定义索引类型
        self.dense_index = {
            "metric_type": "IP",
            "index_type": "IVF_FLAT",
        }
        self.sparse_index = {
            "metric_type": "BM25",
            "index_type": "SPARSE_INVERTED_INDEX"
        }
    
    def create_vector_store(self, docs):
        init_docs = docs[:10]
        self.vectorstore = Milvus.from_documents(
            documents=init_docs,
            embedding=self.embeddings,
            builtin_function=BM25BuiltInFunction(), 
            index_params=[self.dense_index, self.sparse_index],
            vector_field=["dense", "sparse"],
            connection_args={
                "uri": self.URI,
            },
            consistency_level="Bounded", 
            drop_old=False,
        )
        print("已初始化创建 Milvus ‼")

        count = 10
        temp = []
        for doc in tqdm(docs[10:]):
            temp.append(doc)
            if len(temp) >= 5:
                self.vectorstore.aadd_documents(temp)
                count += len(temp)
                temp = []
                print(f"已插⼊ {count} 条数据......")
                time.sleep(1)
        print(f"总共插⼊ {count} 条数据......")
        print("已创建 Milvus 索引完成 ‼")
        return self.vectorstore
    
class Pdf_retriever():
    def __init__(self, client, uri="http://localhost:19530"):
        self.URI = uri
        self.embeddings = ZhipuAIEmbeddings(client=client)
        self.dense_index = {
            "metric_type": "IP",
            "index_type": "IVF_FLAT",
        }
        self.sparse_index = {
            "metric_type": "BM25",
            "index_type": "SPARSE_INVERTED_INDEX"
        }
        self.docstore = InMemoryStore()
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=200,
            chunk_overlap=50,
            length_function=len,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
        )
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

    def create_pdf_vector_store(self, docs):
        self.milvus_vectorstore = Milvus(
            collection_name="pdf_docs",
            embedding_function=self.embeddings,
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
            connection_args={"uri": self.URI},
            consistency_level="Bounded",
            drop_old=True,
        )
        self.retriever = ParentDocumentRetriever(
                vectorstore=self.milvus_vectorstore,
                docstore=self.docstore,
                child_splitter=self.child_splitter,
                parent_splitter=self.parent_splitter,
            )
        count = 0
        temp = []
        for doc in tqdm(docs):
            temp.append(doc)
            if len(temp) >= 10:
                # ParentDocumentRetriever()不⽀持异步等待操作
                self.retriever.add_documents(temp)
                count += len(temp)
                temp = []
                print(f"已插⼊ {count} 条数据......")
                time.sleep(1)
        print(f"总共插⼊ {count} 条数据......")
        print("基于PDF⽂档数据的 Milvus 索引完成 ‼")
        return self.retriever
    
def prepare_document(file_path=['./data/data.jsonl', './data/train.jsonl']):
    # 逐条取出⽂本数据, 创建嵌⼊张量, 然后将张量数据插⼊Milvus
    file_path1 = file_path[0]
    count = 0
    docs = []
    with open(file_path1, 'r', encoding='utf-8') as f:
        for line in f:
            content = json.loads(line.strip())
            prompt = content['query'] + "\n" + content['response']
            temp_doc = Document(page_content=prompt, metadata={"doc_id": 
            str(uuid.uuid4())})
            docs.append(temp_doc)
            count += 1
    print(f"已加载 {count} 条数据!")
    return docs
        
def prepare_pdf_document(file_path="./pdf_output/pdf_detailed_text.xlsx"):
    df = pd.read_excel(file_path)
    df = df.dropna(subset=['text_content'])
    documents = []
    for _, row in df.iterrows():
        text_content = str(row['text_content']) if pd.notna(row['text_content']) else ""
        doc = Document(
            page_content=text_content.strip(),
            metadata={"doc_id": str(uuid.uuid4())}
        )
        documents.append(doc)
    print(f"成功加载 {len(documents)} 个⽂档")
    return documents

if __name__ == "__main__":
    docs = prepare_pdf_document()
    print("预处理 PDF ⽂档数据成功......")
    pdf_vectorstore = Pdf_retriever(client)
    print("创建 PDF Milvus 连接成功......")
    retriever = pdf_vectorstore.create_pdf_vector_store(docs)
    print("创建基于 Milvus 数据库的⽗⼦⽂档检索器成功......")
    print(retriever)
    print("全部初始化完成, 可以开始问答了......")