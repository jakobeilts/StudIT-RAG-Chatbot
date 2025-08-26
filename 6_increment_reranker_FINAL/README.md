# README FINAL ITERATION (RERANKER ADDED)

## What does this project do?

It is a Streamlit RAG (Retrieval Augmented Generation) app:

\- Loads previously embedded documents (FAISS vector index + pickled parent docs)  
\- Retrieves the most relevant source passages using a hybrid (BM25 \+ Vector) strategy  
\- reranks them with a multilingual cross\-encoder  
\- Passes the context to a chat LLM for grounded answers  
\- Allows for Support-Ticket creation
\- Logs Chats in JSON

## Main files

  \- Embeddings client (`AcademicCloudEmbeddings`, is custom and could probably be easier with OpenAI for example)  
  \- FAISS vector store loader  
  \- Parent document store (pickle)  
  \- Text splitter  
  \- Hybrid retriever = `ParentDocumentRetriever` \+ `BM25Retriever` in `EnsembleRetriever`  
  \- cross\-encoder reranker (`jinaai/jina-reranker-v2-base-multilingual`) with `ContextualCompressionRetriever` keeping top 4 chunks  
  \- Chat model initialization (Qwen via an OpenAI\-compatible endpoint)  
  \- Exposes `RETRIEVER` and `LLM` (cached with `@st.cache_resource`)  

\- `ui.py` \- Streamlit UI (chat interface) that imports and uses `RETRIEVER` and `LLM` to answer user questions.

\- `config.py` \- Holds paths like `VECTORSTORE_DIR` and `PARENT_STORE_PATH`.

\- `helper/academicCloudEmbeddings.py` \- Custom embedding wrapper used by the FAISS index.

## Data artifacts (expected)

\- A FAISS index directory at the path in `VECTORSTORE_DIR`  
\- A pickled parent document store at `PARENT_STORE_PATH` (must contain `langchain_core.documents.Document` objects keyed by id)

## Retrieval flow (simplified)

1. User question  
2. Hybrid retrieval:  
   \- Vector: Child chunks retrieve parent docs (semantic)  
   \- Keyword: BM25 over full parent docs  
3. Merge scores (equal weights)  
4. reranking: Cross\-encoder scores each candidate and keeps top 4  
5. Concatenate context  
6. Send to LLM for answer

## Secrets configuration

Create a `.streamlit/secrets.toml`:

```toml
GWDG_API_KEY= KEY FOR GWDG MODELS
BASE_URL="https://chat-ai.academiccloud.de/v1"
BASE_URL_EMBEDDINGS="https://chat-ai.academiccloud.de/v1/embeddings"
OPENAI_API_KEY= NOT NECESSARY IF YOU ONLY USE GWDG MODELS (ADJUST IN THE FILES ACCORDINGLY)

[EMAIL]
SMTP_SERVER = "smtp.web.de" EXAMPLE FOR USING web.de
SMTP_PORT   = 587 FOR EXAMPLE
SMTP_USER   = EMAIL ADRESS THAT SENDS THE EMAIL
SMTP_PASS   = PASSWORD FOR THE EMAIL ACCOUNT THAT SENDS THE EMAIL
SUPPORT_TO  = EMAIL ADRESS THAT RECEIVES THE SUPPORT TICKETS
```

## Install and run

```bash
# YOU NEED A STREAMLIT SECRETS FILE FIRST! LOOK ABOVE!
# create virtual environment
python -m venv .venv
# activate it
source .venv/bin/activate
# install dependencies
pip install -r requirements.txt
# run the Jupyter Notebooks to fetch the data from the wiki and store it for the app to us
# you can skip this if you already have the FAISS index and parent docs (RUNNING THE JUPYTER NOTEBOOKS MIGHT TAKE A WHILE)
# the jupyter notebooks in question are "1_crawl.ipynb" and "2_chunk_and_store.ipynb"
# run the app
streamlit run streamlit_app.py
```

## Evaluate
The "evaluate.ipynb" does not need to be used. It can be for testing though.