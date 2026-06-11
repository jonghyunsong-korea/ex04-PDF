# pip install -U langchain-community langchain-text-splitters pypdf

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

file_path = "현진건-운수좋은날+B3356-개벽.pdf"  # PDF 파일 경로를 지정하세요
# PDF 파일을 로드하고 페이지 단위로 분할
loader = PyPDFLoader(file_path)
# PDF 파일을 페이지 단위로 로드하여 Document 객체 리스트로 반환
pages = loader.load_and_split()

# RecursiveCharacterTextSplitter를 사용하여 페이지 단위로 분할된 Document 객체 리스트를 텍스트 조각(Chunk) 객체 리스트로 변환
text_splitter = RecursiveCharacterTextSplitter(
     # 텍스트 조각의 최대 길이 (문자 수)
    chunk_size = 300,
     # 텍스트 조각 간의 겹침 길이 (문자 수), 겹침이 없으면 0으로 설정, 겹침이 있으면 chunk_size보다 작아야 함
     # 예: chunk_size가 300이고 chunk_overlap이 20이면, 첫 번째 조각은 0~299 문자, 두 번째 조각은 280~579 문자, 세 번째 조각은 560~859 문자와 같이 겹침이 발생
    chunk_overlap = 20,
     # 텍스트 조각의 실제 길이를 계산하는 함수, 기본값은 len 함수로 문자 수를 계산, 필요에 따라 단어 수나 다른 기준으로 길이를 계산하도록 커스터마이징 가능
    length_function = len,
     # 텍스트 조각을 구분하는 구분자, 기본값은 "\n\n"으로 문단 구분, 필요에 따라 다른 구분자를 사용할 수 있음
     # 예: "\n"으로 줄바꿈을 기준으로 분할하거나, " "으로 공백을 기준으로 분할할 수 있음
     # 텍스트 조각을 구분하는 구분자가 정규식인지 여부, 기본값은 False로 일반 문자열로 처리, True로 설정하면 separator가 정규식 패턴으로 해석되어 텍스트를 분할할 때 정규식 매칭이 사용됨
    is_separator_regex = False,
)

# 페이지 단위로 분할된 Document 객체 리스트를 텍스트 조각(Chunk) 객체 리스트로 변환
texts = text_splitter.split_documents(pages)


if texts:
    print("--- [첫 번째 텍스트 조각(Chunk) 객체 출력] ---")
    print(texts[0])
    
    print("\n--- [첫 번째 조각의 실제 텍스트 내용만 출력] ---")
    print(texts[0].page_content)
else:
    print("분할된 텍스트 조각이 없습니다. PDF 파일 내용을 확인해 주세요.")