import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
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
import streamlit as st

# ================= 配置区域 =================
# 页面标题
st.set_page_config(page_title="私人医疗 AI 助手", page_icon="🏥", layout="wide")
st.title("🏥 智能医疗问答系统 (RAG)")

# 路径配置 (请确保和你之前的一致)
MODEL_PATH = "./save_model/qwen_medical" # <--- 修改这里
DB_PATH = "./chroma_db"

# ================= 核心逻辑 (带缓存) =================
# 使用 @st.cache_resource 装饰器，确保模型和数据库只加载一次
# 否则每次对话页面刷新都会重新加载 10GB 的模型，会卡死

@st.cache_resource
def load_rag_chain():
    print("正在初始化 RAG 系统...")
    
    # 1. 加载 Embedding
    embeddings = HuggingFaceEmbeddings(
        model_name="save_model/BAAI",
        model_kwargs={'device': 'cuda:0'}
    )
    
    # 2. 加载向量数据库
    if not os.path.exists(DB_PATH):
        st.error(f"找不到向量数据库 {DB_PATH}，请先运行 rag_system_pro.py 构建库！")
        return None
        
    vectorstore = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
    def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs)
    
    # 3. 加载 LLM
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True
        )
    except Exception as e:
        st.error(f"模型加载失败: {e}")
        return None

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=2048,
        temperature=0.3,
        top_p=0.9,
        repetition_penalty=1.1
    )
    
    llm = HuggingFacePipeline(pipeline=pipe)
    
    # 4. 定义 Prompt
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
    output_parser = StrOutputParser()
    qa_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | QA_CHAIN_PROMPT
        | llm
        | output_parser
    )
    print("RAG 系统初始化完成！")
    return qa_chain, retriever

# 加载链
qa_chain, retriever = load_rag_chain()

# ================= 聊天界面逻辑 =================

# 初始化聊天历史
if "messages" not in st.session_state:
    st.session_state.messages = []

# 显示历史消息
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 处理用户输入
if prompt := st.chat_input("请描述您的症状或问题..."):
    # 1. 显示用户消息
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 2. 生成回答
    if qa_chain:
        with st.chat_message("assistant"):
            with st.spinner("正在查阅医疗文献并思考..."):
                try:
                    result_text = qa_chain.invoke(prompt)
                    source_docs = retriever.invoke(prompt)
                    
                    # 显示回答
                    st.markdown(result_text)
                    
                    # 显示参考来源 (折叠起来，不占用视线)
                    with st.expander("📚 查看参考来源 (PDF片段)"):
                        for i, doc in enumerate(source_docs):
                            source_name = os.path.basename(doc.metadata.get('source', '未知'))
                            page_num = doc.metadata.get('page', 0) + 1
                            st.markdown(f"**来源 {i+1}:** *{source_name} (第 {page_num} 页)*")
                            st.caption(doc.page_content[:200] + "...") # 只显示前200字
                            st.divider()
                            
                    # 保存助手消息到历史
                    st.session_state.messages.append({"role": "assistant", "content": result_text})
                    
                except Exception as e:
                    st.error(f"生成出错: {e}")
