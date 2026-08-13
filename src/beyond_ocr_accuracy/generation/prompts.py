DOCUMENT_QA_PROMPT = """You are answering a question using the provided document image.
Use only the information visible in the document.
If the answer is not supported by the document, say "not enough evidence".

Question: {question}
Answer:"""


def build_document_qa_prompt(question: str) -> str:
    return DOCUMENT_QA_PROMPT.format(question=question)
