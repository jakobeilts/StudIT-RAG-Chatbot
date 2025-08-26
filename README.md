# StudIT Chatbot – End\-to\-End RAG Pipeline (All Iterations)

## 1\. Overview and Notes
#### This is the code for my Master Thesis where I built a RAG-Chatbot for StudIT. I started with the "rag_only"-folder where 3 Jupyter Notebooks perform a simple RAG. Every Folder has its own README by the way. Therefore you can see "rag_only/README.md" for how to use it. The "1_increment"-folder is the same pipeline but as a streamlit app. It has a "real" UI. From there I added functions where each iteration has a function that optmized the system. The last iteration is "6_increment_reranker_FINAL". If you just want to use this System only check out this folder. If you are interested in the development check out the other folders as well. I tried to write good comments and the last iteration also has an optimized architecture. The last iteration is the best code with the best documentation. If the app is implemented you should implement the last iteration as it is the best functioning one. 

## 2\. Evolution Across Iterations
1. Basic Prototype (`rag_only`): Crawl \+ chunk \+ embed \+ FAISS similarity search \+ simple generate.
2. Iteration 1: First Streamlit app using prebuilt FAISS index and parent docs.
3. Iteration 2: Improved prompt engineering.
4. Iteration 3: Parent document retriever (child chunk → parent reconstruction).
5. Iteration 4: Contextual retrieval enhancements.
6. Iteration 5: Hybrid retrieval (FAISS vectors \+ BM25) ensemble.
7. Final (Iteration 6): Hybrid retrieval \+ cross\-encoder reranking (`jinaai/jina-reranker-v2-base-multilingual`) → top K compressed context to LLM.

## 3\. Core Capabilities (Final State)
- Web crawling of predefined StudIT pages.
- Text cleaning, splitting (recursive splitter), and structured `Document` storage.
- Embedding via custom `AcademicCloudEmbeddings` (OpenAI\-compatible API).
- FAISS vector store for child chunks plus parent document store (pickle).
- Hybrid retrieval: vector parent reconstruction \+ BM25 lexical scoring.
- Score fusion and multilingual cross\-encoder reranking (keep top 4).
- Grounded answer generation with cited unique source URLs.
- Streamlit chat UI with session history.
- JSON chat logging.
- Support ticket email submission.
- Configurable via `secrets.toml` and `config.py`.

## 4\. Key Components
- Data ingestion: crawling notebooks (`1_crawl.ipynb`).
- Preprocessing: chunking \+ embedding (`2_chunk_and_store.ipynb`).
- Storage: FAISS directory (`faiss_child_index` or earlier `faiss_wiki_index`) \+ `parent_store.pkl` \+ `docs.pkl.gz`.
- Retrieval Layer:
  - Vector: child chunk → parent aggregation (`ParentDocumentRetriever`).
  - BM25: full parent docs.
  - Ensemble fusion (equal weighting).
  - Cross\-encoder reranker inside `ContextualCompressionRetriever`.
- Generation: Chat LLM (e.g. `meta-llama-3.1-8b-instruct` early, later Qwen via Academic Cloud).
- UI: `streamlit_app.py` (earlier) or split architecture (`ui.py` plus initialization module exporting `RETRIEVER` and `LLM`).
- Utilities: `helper/academicCloudEmbeddings.py`.

## 5\. Data Flow (Final Pipeline)
1. Crawl target URLs → raw HTML.
2. Strip noise (scripts/styles) → cleaned text.
3. Create `Document` objects with metadata (`url`, `title`, ids).
4. Split into overlapping child chunks.
5. Embed chunks → store vectors (FAISS) and parent mapping.
6. User query arrives.
7. Hybrid retrieval:
   - Vector search (child chunks) → collect parent docs.
   - BM25 over parents.
8. Score merge → candidate parents.
9. Expand / form candidate chunks.
10. Cross\-encoder rerank → top 4.
11. Concatenate context (ordered by rerank score).
12. Prompt assembly (instruction \+ context \+ question).
13. LLM call → structured answer.
14. Extract unique source URLs.
15. Log interaction \+ optional support ticket.

## 6\. Directory / Artifact Summary
- `rag_only/`: Notebook prototype.
- `1_increment/` ... `6_increment_reranker_FINAL/`: Iterative Streamlit app versions with README per stage.
- `faiss_wiki_index/` or `faiss_child_index/`: Vector store directory.
- `docs.pkl.gz`: Raw crawled documents list.
- `parent_store.pkl`: Parent doc mapping keyed by id.
- `evaluate.ipynb`: Optional experimentation.
- `helper/academicCloudEmbeddings.py`: Embedding client.

## 7\. Configuration
Secrets file ` .streamlit/secrets.toml`:
```
GWDG_API_KEY = "..."
BASE_URL = "https://chat-ai.academiccloud.de/v1"
BASE_URL_EMBEDDINGS = "https://chat-ai.academiccloud.de/v1/embeddings"
OPENAI_API_KEY = "..." (optional if reusing GWDG key)

[EMAIL]
SMTP_SERVER = "..."
SMTP_PORT = 587
SMTP_USER = "..."
SMTP_PASS = "..."
SUPPORT_TO = "..."
```
Paths (final iteration) centralized in `config.py` (e.g. `VECTORSTORE_DIR`, `PARENT_STORE_PATH`).

## 8\. Installation \& Execution (End\-to\-End)
```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Prepare secrets file as above
# Build artifacts if not present:
jupyter notebook rag_only/1_crawl.ipynb
jupyter notebook rag_only/2_chunk_and_store.ipynb
# Run latest app (final iteration directory):
streamlit run streamlit_app.py
```



## 9\. Logging \& Support
- Each chat turn appended to JSON (timestamp, question, answer, sources).
- Support ticket form triggers SMTP email using `[EMAIL]` settings.


## 10\. Maintenance Notes
- Rebuild embeddings after content changes to source pages.
- Monitor API rate limits (Academic Cloud).
- Keep reranker model local or cached to avoid cold start latency.

## 11\. Evaluation (Optional)
`evaluate.ipynb` can:
- Run a set of benchmark questions.
- Track retrieval hit rate (source present in top K before and after rerank).