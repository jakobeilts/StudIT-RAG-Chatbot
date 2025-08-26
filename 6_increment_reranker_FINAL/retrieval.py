import pickle
import streamlit as st
from typing import Dict, List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chat_models import init_chat_model
from langchain.retrievers import ParentDocumentRetriever, EnsembleRetriever
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import ContextualCompressionRetriever as _CCR
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from helper.academicCloudEmbeddings import AcademicCloudEmbeddings

from config import VECTORSTORE_DIR, PARENT_STORE_PATH


def build_embedder() -> AcademicCloudEmbeddings:
    # create embedding model. this can be easier if openai were used for example
    return AcademicCloudEmbeddings(
        api_key=st.secrets["GWDG_API_KEY"],
        url=st.secrets["BASE_URL_EMBEDDINGS"],
    )

def load_vectorstore(embedder: AcademicCloudEmbeddings) -> FAISS:
    # load FAISS index saved earlier
    return FAISS.load_local(
        str(VECTORSTORE_DIR),
        embedder,
        allow_dangerous_deserialization=True,   # needed because we use pickle file (dont ask me why)
    )

def load_parent_store() -> Dict[str, Document]:
    # load parent docs from pickle file
    with open(PARENT_STORE_PATH, "rb") as f:
        return pickle.load(f)

def build_splitter() -> RecursiveCharacterTextSplitter:
    # text splitter for chunking
    return RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""],
    )

def build_hybrid_retriever():
    embedder = build_embedder()
    vector_store = load_vectorstore(embedder)
    parent_store = load_parent_store()
    splitter = build_splitter()

    # fetch parent docs using child chunk embeddings
    dense_parent = ParentDocumentRetriever(
        vectorstore=vector_store,
        docstore=parent_store,
        child_splitter=splitter,
        search_kwargs={"k": 10},    # how many to fetch
    )

    # this is for fallback (multiple ways to get parent docs)
    parent_docs: List[Document] = []
    try:
        parent_docs = list(parent_store.values())  # type: ignore[attr-defined]
    except Exception:
        parent_docs = []
    if not parent_docs:
        try:
            if hasattr(parent_store, "yield_keys"):
                keys = list(parent_store.yield_keys())  # type: ignore[attr-defined]
                if hasattr(parent_store, "mget"):
                    parent_docs = parent_store.mget(keys)  # type: ignore[attr-defined]
                else:
                    parent_docs = [parent_store.get(k) for k in keys if getattr(parent_store, "get", None)]  # type: ignore[attr-defined]
        except Exception:
            parent_docs = []
    if not parent_docs:
        try:
            if hasattr(parent_store, "keys") and hasattr(parent_store, "get"):
                keys = list(parent_store.keys())  # type: ignore[attr-defined]
                parent_docs = [parent_store.get(k) for k in keys]  # type: ignore[attr-defined]
        except Exception:
            parent_docs = []

    # keep only realy Document objects
    parent_docs = [d for d in parent_docs if isinstance(d, Document)]
    if not parent_docs:
        import streamlit as st
        st.error("Konnte keine Parent-Dokumente laden. Prüfe 'parent_store.pkl'.")
        st.stop()

    # keyword search (BM25) on parent docs
    bm25 = BM25Retriever.from_documents(parent_docs)
    bm25.k = 10

    # Hybrid Retriever (Keyword + Vector)
    hybrid = EnsembleRetriever(
        retrievers=[dense_parent, bm25],
        weights=[0.5, 0.5],
    )

    # RERANKING (NEW)
    try:
        ce = HuggingFaceCrossEncoder(
            model_name="jinaai/jina-reranker-v2-base-multilingual"
        )
        compressor = CrossEncoderReranker(model=ce, top_n=4)    # keeping best 4 chunks
        return _CCR(
            base_retriever=hybrid,
            base_compressor=compressor,
        )
    except Exception:
        # if the model fails to load we dont use the reranker
        return hybrid

def build_llm():
    # create chat model
    return init_chat_model(
        "qwen3-32b",
        model_provider="openai",
        base_url=st.secrets["BASE_URL"],
        temperature=0.3,
        api_key=st.secrets["GWDG_API_KEY"],
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )

@st.cache_resource(show_spinner="Initialisiere Modelle…")
def init_resources():
    # build retriever and LLM once and keep in cache
    retriever = build_hybrid_retriever()
    llm = build_llm()
    return retriever, llm

# Public objects used elsewhere
RETRIEVER, LLM = init_resources()