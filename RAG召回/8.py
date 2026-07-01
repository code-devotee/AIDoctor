import os
import textwrap
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import List

class KnowledgeChunk(BaseModel):
    chunk_title: str = Field(description="这个知识块的简洁明了的标题")
    chunk_text: str = Field(description="从原⽂中提取并重组的, ⾃包含的⽂本内容")
    representative_question: str = Field(description="⼀个可以被这个块内容直接回答的典型问题")

class ChunkList(BaseModel):
    chunks: List[KnowledgeChunk]

parser = PydanticOutputParser(pydantic_object=ChunkList)

prompt_template ="""
【⻆⾊】:你是⼀位顶尖的科学⽂档分析师，你的任务是将复杂的科学⽂本段落，分解成⼀组核⼼的、⾃包含的“知识
块(KnowledgeChunks)”。
【核⼼任务】:阅读⽤户提供的⽂本段落，识别其中包含的独⽴的核⼼概念。
【规则】:
1.**⾃包含性**:每个“知识块”必须是“⾃包含的(self-contained)”。
2.**概念单⼀性**:每个“知识块”应该只围绕⼀个核⼼概念。
3.**提取并重组**:从原⽂中提取与该核⼼概念相关的所有句⼦，并将它们组合成⼀个通顺、连贯的段落。
4.**遵循格式**:严格按照下⾯的JSON格式指令来构建你的输出。
{format_instructions}
【待处理⽂本】:
{paragraph_text}
"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["paragraph_text"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

os.environ['DEEPSEEK_API_KEY'] = 'sk-9f218c6b75cf4616bcb1d8c4f161fe95'
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")

llm = ChatOpenAI(
    model="deepseek-v4-pro", # 或者使⽤ "deepseek-v4-flash"
    openai_api_key=deepseek_api_key, # 你的 DeepSeek API 密钥
    base_url="https://api.deepseek.com/v1", # DeepSeek 的 API 端点
    temperature=0.7, # 控制创造性, 根据需求调整
    max_tokens=2048, # 根据模型最⼤上下⽂窗⼝调整
).bind(response_format={"type": "json_object"})

chain = prompt | llm | parser

def agentic_chunker(paragraph_text: str) -> List[KnowledgeChunk]:
    try:
        result: ChunkList = chain.invoke({"paragraph_text": paragraph_text})
        return result.chunks
    except Exception as e:
        return []
    except Exception as e:
        return []
    
document ="""
⽔循环，也称为⽔⽂循环，描述了⽔在地球表⾯、之上和之下的连续运动。这个循环⾄关重要，因为它确保了⽔对所
有⽣命形式的可⽤性。循环的第⼀阶段是蒸发，这是⽔从海洋、湖泊和河流等表⾯转化为⽔蒸⽓并上升到⼤⽓中的过
程，植物的蒸腾作⽤也对此有贡献。当温暖、潮湿的空⽓上升并冷却时，会发⽣第⼆阶段：凝结。在这个阶段，⽔蒸
⽓变回微⼩的液态⽔滴，形成云。随着这些⽔滴碰撞并增⻓，它们最终变得⾜够重，以降⽔的形式落回地球，这是第
三阶段，形式可以是⾬、雪、⾬夹雪或冰雹。最后，⼀旦⽔到达地⾯，它可能以多种⽅式移动，构成了第四个阶段：
汇集。⼀些⽔会作为地表径流流⼊河流、湖泊和海洋。其他⽔则会渗⼊地下，成为地下⽔，最终也可能返回地表或海
洋，从⽽重新开始整个循环。
"""

paragraphs = document.strip().split('\n\n')
all_chunks =[]

for i, para in enumerate(paragraphs):
    print(f"--- 正在处理第 {i + 1} / {len(paragraphs)} 段 ---")
    # 调⽤新函数
    chunks_from_para = agentic_chunker(para)
    if chunks_from_para:
        all_chunks.extend(chunks_from_para)

print(f"成功从该段落中提取了 {len(chunks_from_para)} 个知识块.")
if not all_chunks:
    print("未能⽣成任何知识块!")
else:
    for i, chunk in enumerate(all_chunks):
        print(f"【知识块 {i + 1}】")
        print(f" - 标题: {chunk.chunk_title}")
        print(f" - 代表性问题: {chunk.representative_question}")
        print(f" - ⽂本内容:")
        wrapped_text = textwrap.fill(chunk.chunk_text, width=78, initial_indent=' ', subsequent_indent=' ')
        print(wrapped_text)
        print("-" * 80)