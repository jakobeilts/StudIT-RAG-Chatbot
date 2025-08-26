# README (Iteration 5 – Hybrid Retriever added)

## What does this project do?

It is a Streamlit RAG (Retrieval Augmented Generation) app:

\- Loads previously embedded documents (FAISS vector index + pickled parent docs)  
\- Retrieves the most relevant source passages using a hybrid (BM25 \+ Vector) strategy  
\- Passes the context to a chat LLM for grounded answers  
\- Allows for Support-Ticket creation
\- Logs Chats in JSON

## Main files
\- `streamlit_app.py` (all logic: config, retrieval, graph, UI, logging, support mail)  
\- `helper/academicCloudEmbeddings.py` (custom embedding client)  
\- FAISS index directory at `faiss_child_index` (relative to app)  
\- Parent document pickle at `parent_store.pkl`

## Retrieval flow (simplified)
1. User question  
2. Hybrid retrieval:  
   \- Vector: Child chunks retrieve parent docs (semantic)  
   \- Keyword: BM25 over full parent docs  
3. Merge scores (equal weights)  
5. Concatenate context  
6. Send to LLM for answer

## Secrets configuration
Create `.streamlit/secrets.toml`:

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