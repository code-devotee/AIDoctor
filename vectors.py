import os
from pydantic import BaseModel
from tqdm import tqdm
import json
import uuid
import time
from zhipuai import ZhipuAI
from langchain.embeddings.base import Embeddings
from langchain_core.documents import Document
from langchain_milvus import Milvus, BM25BuiltInFunction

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
    
class Milvus_vector():
    def __init__(self, client, uri="./milvus_agent.db"):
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
        count = 10
        # temp = []
        # for doc in tqdm(docs[10:]):
        #     temp.append(doc)
        #     if len(temp) >= 3:
        #         self.vectorstore.add_documents(temp)
        #         count += len(temp)
        #         temp = []
        #         print(f"已插入 {count} 条数据......")
        #         time.sleep(1)
        temp = []
        for doc in tqdm(docs[10:]):
            temp.append(doc)
            if len(temp) >= 5:
                try:
                    self.vectorstore.add_documents(temp)
                    count += len(temp)
                    print(f"已插入 {count} 条数据......")
                    time.sleep(1)
                except Exception as e:
                    print(f"批量插入失败，拆分为单条重试：{e}")
                    # 逐条插入
                    for single_doc in temp:
                        try:
                            self.vectorstore.add_documents([single_doc])
                            count += 1
                            time.sleep(1)
                        except Exception as single_e:
                            print(f"单条插入失败，跳过：{single_e}")
                            # 打印文档内容以便排查
                temp = []
                time.sleep(1)


        print(f"已插入 {count} 条数据......")
        print("Milvus向量数据库创建完成!")
        return self.vectorstore
    
def prepare_document(file_path=['./data/dialog.jsonl']):
    file_path1 = file_path[0]
    count = 0
    docs = []
    with open(file_path1, 'r', encoding='utf-8') as f:
        for line in f:
            content = json.loads(line.strip())
            prompt = content['query'] + "\n" + content['response']
            temp_doc = Document(page_content=prompt, metadata={"doc_id": str(uuid.uuid4())})
            docs.append(temp_doc)
            count += 1

    return docs

if __name__ == "__main__":
    docs = prepare_document()
    print("预处理文档数据成功......")
    milvus_vectorstore = Milvus_vector(client)
    print("创建Milvus连接成功......")
    vectorstore = milvus_vectorstore.create_vector_store(docs)
    print("Milvus向量数据库创建完成......")
