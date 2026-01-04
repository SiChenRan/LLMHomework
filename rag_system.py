import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ.setdefault('HF_HUB_MIRROR', 'https://hf-mirror.com')
os.environ.setdefault('HF_HUB_ENABLE_HF_TRANSFER', '1')
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
os.environ.setdefault('HF_HUB_ENABLE_FALLBACK_TO_MIRROR', '1')
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '600')
os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '5')
os.environ.setdefault('HF_HOME', os.path.expanduser('~/.cache/huggingface'))
os.environ.setdefault('TRANSFORMERS_CACHE', os.path.expanduser('~/.cache/huggingface/transformers'))
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.makedirs('./offload', exist_ok=True)
import torch
import glob
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

# ==================== 1. 配置路径 ====================
# 【重要】请修改为你实际导出的模型路径
MODEL_PATH = "./save_model/qwen_medical"  

# PDF 书籍存放的文件夹路径 (会自动扫描里面的所有 pdf)
DOCS_DIR = "./book"

# 向量数据库保存路径
DB_PATH = "./chroma_db"

# ==================== 2. 初始化 Embedding 模型 ====================
# 注意：Embedding 模型必须在加载数据库之前初始化，因为它需要用来“读”向量
print("正在初始化 Embedding 模型 (BAAI/bge-m3)...")
embeddings = HuggingFaceEmbeddings(
    model_name="save_model/BAAI",
    model_kwargs={'device': 'cuda:0'}
)

# ==================== 3. 加载/构建 向量数据库 (核心优化逻辑) ====================
if os.path.exists(DB_PATH) and os.listdir(DB_PATH):
    print(f"✅ 检测到已有向量数据库 {DB_PATH}，直接加载...")
    # 直接加载，跳过漫长的文档处理过程
    vectorstore = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
else:
    print(f"⚠️ 未检测到数据库，开始扫描 {DOCS_DIR} 文件夹构建（第一次运行会比较慢）...")
    
    # 检查书籍文件夹是否存在
    if not os.path.exists(DOCS_DIR):
        os.makedirs(DOCS_DIR)
        print(f"❌ 文件夹 {DOCS_DIR} 不存在，已自动创建。")
        print(f"请把你的 PDF 医学书籍放入 {DOCS_DIR} 文件夹，然后重新运行此脚本。")
        exit()
    
    # 检查文件夹里有没有 PDF
    if not glob.glob(os.path.join(DOCS_DIR, "*.pdf")):
        print(f"❌ {DOCS_DIR} 文件夹里没有找到 PDF 文件！请放入文件后重试。")
        exit()

    # 使用 DirectoryLoader 批量加载
    loader = DirectoryLoader(DOCS_DIR, glob="*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    print(f"📚 成功加载 {len(documents)} 页文档。")

    # 切分文档
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, 
        chunk_overlap=200
    )
    all_splits = text_splitter.split_documents(documents)
    print(f"✂️ 文档切分完成，共 {len(all_splits)} 个片段。")
    
    print("🚀 正在构建向量数据库 (Chroma)...")
    vectorstore = Chroma.from_documents(
        documents=all_splits, 
        embedding=embeddings,
        persist_directory=DB_PATH
    )
    print("💾 数据库已保存，下次运行将直接加载。")

# 创建检索器
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

# ==================== 4. 加载微调后的模型 (LLM) ====================
print(f"正在加载微调模型: {MODEL_PATH} ...")

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
except Exception as e:
    print(f"❌ 模型加载失败，请检查路径是否正确: {e}")
    exit()

# 创建推理管道
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=512,
    temperature=0.3, # 医疗建议严谨一点，调低温度
    top_p=0.9,
    repetition_penalty=1.1
)

llm = HuggingFacePipeline(pipeline=pipe)

# ==================== 5. 定义 Prompt 模板 ====================
template = """
你是一名专业的医疗助手。请基于以下提供的参考信息回答用户的问题。
如果你不知道答案，请直接说“根据现有信息无法回答”，不要编造内容。

【参考信息】：
{context}

【用户问题】：
{question}

【回答】：
"""
QA_CHAIN_PROMPT = PromptTemplate.from_template(template)

# ==================== 6. 构建 RAG 问答链 ====================
output_parser = StrOutputParser()
qa_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | QA_CHAIN_PROMPT
    | llm
    | output_parser
)

# ==================== 7. 交互式测试 ====================
print("\n" + "="*50)
print("🏥 中文医疗 RAG 系统已就绪！")
print("📚 当前知识库模式: " + ("已有数据库加载" if os.path.exists(DB_PATH) else "新构建"))
print("="*50)

while True:
    query = input("\n👨‍⚕️ 请提问 (输入 'exit' 退出): ")
    if query.lower() in ['exit', 'quit']:
        break
    
    if not query.strip():
        continue

    print("Thinking...")
    # 调用链进行回答
    try:
        answer = qa_chain.invoke(query)
        docs = retriever.invoke(query)
        result = {"result": answer, "source_documents": docs}
        
        print("\n🤖 模型回答:")
        print(result['result'])
        
        print("\n📄 参考来源:")
        seen_sources = set()
        for doc in result['source_documents']:
            # 获取文件名（从路径中提取）
            source_name = os.path.basename(doc.metadata.get('source', '未知来源'))
            page_num = doc.metadata.get('page', 0) + 1
            source_key = f"{source_name} (第{page_num}页)"
            
            if source_key not in seen_sources:
                content_preview = doc.page_content[:50].replace('\n', ' ')
                print(f"- {source_key}: {content_preview}...")
                seen_sources.add(source_key)
                
    except Exception as e:
        print(f"❌ 发生错误: {e}")
