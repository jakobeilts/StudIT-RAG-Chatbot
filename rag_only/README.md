# README (BASIC RAG PIPELINE)

## What does this project do?

It is a minimal Streamlit / LangChain RAG (Retrieval Augmented Generation) prototype:

\- Crawls a predefined list of StudIT web pages  
\- Extracts and cleans visible text into `langchain` `Document` objects  
\- Splits content into overlapping chunks  
\- Builds and saves a FAISS vector index with custom AcademicCloud embeddings (Embeddings Model from GWDG)  
\- Loads the vector store and runs a retrieval → prompt → LLM answer flow  
\- Returns answers with cited source URLs (deduplicated)  

## Main files

\- `rag_only/1_crawl.ipynb` \- Crawls URLs from `helper/list_of_all_html.py`, strips scripts/styles, stores cleaned `Document` objects as compressed pickle `docs.pkl.gz`.  
\- `rag_only/2_chunk_and_store.ipynb` \- Loads `docs.pkl.gz`, splits into chunks (recursive splitter), embeds with `AcademicCloudEmbeddings`, saves FAISS index at `faiss_wiki_index/`.  
\- `rag_only/3_retrieval_and_generation.ipynb` \- Loads FAISS index, builds a simple 2‑node LangGraph (retrieve → generate), applies a system prompt, returns structured answer plus sources.  
\- `helper/academicCloudEmbeddings.py` \- Custom embedding client for Academic Cloud (OpenAI‑compatible embeddings endpoint).  
\- `helper/list_of_all_html.py` \- Supplies the list of source URLs.  

## Data artifacts (expected)

\- `docs.pkl.gz` \- Gzipped pickle list of `langchain.docstore.document.Document` objects (raw crawled pages).  
\- `faiss_wiki_index/` \- Directory holding the saved FAISS index (vectors + metadata).  

## Retrieval flow (simplified)

1. User question  
2. Vector similarity search over chunk embeddings (default `similarity_search`)  
3. Collected chunks concatenated as context  
4. Prompt template injects context + question  
5. Chat LLM (`meta-llama-3.1-8b-instruct` via GWDG) invoked with structured output schema  
6. Postprocess sources: extract unique `url` metadata values  
7. Return `{ answer, sources }`

## Graph structure

\- `retrieve` node: FAISS `similarity_search(question)`  
\- `generate` node: builds prompt, structured output (`AnswerWithSources`), replaces sources with metadata URLs  
\- Compiled via `StateGraph` (LangGraph) into a linear pipeline  

## Secrets configuration

Create `.streamlit/secrets.toml` (used inside notebooks for `st.secrets[...]`):

```toml
GWDG_API_KEY = "YOUR_KEY"
BASE_URL = "https://chat-ai.academiccloud.de/v1"
BASE_URL_EMBEDDINGS = "https://chat-ai.academiccloud.de/v1/embeddings"
# OPENAI_API_KEY optional if reusing GWDG key (code sets it from GWDG_API_KEY when missing)
```

## Install and run

```bash
# create and activate virtual environment
python -m venv .venv
source .venv/bin/activate    # macOS / Linux

# install dependencies
pip install -r requirements.txt

# add .streamlit/secrets.toml (see above)

# 1. Crawl (creates docs.pkl.gz)
jupyter notebook rag_only/1_crawl.ipynb   # or run all cells headless

# 2. Chunk + build FAISS (creates faiss_wiki_index/)
jupyter notebook rag_only/2_chunk_and_store.ipynb

# 3. Retrieval + generation demo
jupyter notebook rag_only/3_retrieval_and_generation.ipynb
```