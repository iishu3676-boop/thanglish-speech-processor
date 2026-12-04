from io import BytesIO
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def build_retriever(uploaded_files):
    docs = []
    for file in uploaded_files:
        suffix = file.name.lower().rsplit(".", 1)[-1]
        if suffix == "txt":
            content = file.getvalue().decode("utf-8", errors="replace")
            docs.append(Document(page_content=content, metadata={"source": file.name}))
        elif suffix == "pdf":
            # Save PDF bytes temporarily because PyPDFLoader uses a path.
            import tempfile, os
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(file.getvalue())
                path = tmp.name
            try:
                loaded = PyPDFLoader(path).load()
                for doc in loaded:
                    doc.metadata["source"] = file.name
                docs.extend(loaded)
            finally:
                os.unlink(path)
        else:
            continue
    if not docs:
        return None
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 3})

def retrieve_context(retriever, query, top_k=3):
    if not retriever:
        return ""
    retriever.search_kwargs["k"] = top_k
    docs = retriever.invoke(query)
    return "\n\n".join(d.page_content for d in docs)
