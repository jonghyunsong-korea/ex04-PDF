import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_classic.retrievers import MultiQueryRetriever
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# 환경 변수 로드 (.env 파일에서 OpenAI API 키 등을 가져옵니다)
load_dotenv()

# Streamlit 페이지 설정
st.set_page_config(page_title="PDF Q&A 챗봇", page_icon="📚", layout="centered")

# --- 1. RAG 체인 초기화 및 캐싱 ---
# st.cache_resource를 사용하면 앱이 재실행되어도 문서를 매번 새로 로드하지 않아 속도가 매우 빨라집니다.
@st.cache_resource
def initialize_rag_chain():
    # PDF 로드 및 분할
    loader = PyPDFLoader("unsu.pdf")
    pages = loader.load_and_split()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,             # 하나의 청크가 가질 최대 글자 수
        chunk_overlap=20,           # 청크 간 문맥 연결을 위해 겹칠 글자 수
        length_function=len,        # 길이 측정 기준
        is_separator_regex=False,   # 구분 기호의 정규표현식 해석 여부
    )
    texts = text_splitter.split_documents(pages)

    # 임베딩 모델 및 벡터 DB 구성
    embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")
    db = Chroma.from_documents(texts, embeddings_model)

    # LLM 및 Retriever 설정
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    retriever_from_llm = MultiQueryRetriever.from_llm(
        retriever=db.as_retriever(), 
        llm=llm
    )

    # 프롬프트 템플릿 설정
    system_prompt = (
        "너는 질문-답변을 돕는 유능한 비서야. "
        "아래 제공된 맥락(context)만을 사용하여 질문에 답해줘. "
        "답을 모르면 모른다고 하고, 절대 답변을 지어내지 마.\n\n"
        "{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # 체인 생성
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever_from_llm, question_answer_chain)
    
    return rag_chain

# --- 2. 화면 UI 구성 ---
st.title("📚 운수 좋은 날 - Q&A 챗봇")
st.markdown("`unsu.pdf` 문서 내용에 대해 자유롭게 질문해 보세요!")

# 벡터 DB와 체인을 로드 (최초 1회만 실행됨)
with st.spinner("문서를 로딩하고 분석하는 중입니다. 잠시만 기다려주세요..."):
    rag_chain = initialize_rag_chain()

st.divider()

# 사용자로부터 질문을 입력받는 UI
question = st.text_input("💬 질문을 입력하세요:", placeholder="예: 아내가 사달라고 했던 음식은 무엇이야?")

# '답변 받기' 버튼 또는 엔터 입력 시 동작
if st.button("답변 받기") or question:
    if question.strip():
        with st.spinner("문서에서 정답을 찾고 있습니다..."):
            # RAG 체인 실행
            response = rag_chain.invoke({"input": question})
            
            # 결과 화면 출력
            st.subheader("--- [최종 답변] ---")
            st.info(response['answer'])
    else:
        st.warning("질문 내용을 먼저 입력해 주세요.")