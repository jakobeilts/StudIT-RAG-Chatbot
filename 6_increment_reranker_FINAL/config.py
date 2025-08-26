import pathlib

BASE: pathlib.Path = pathlib.Path(__file__).parent.resolve()
VECTORSTORE_DIR = BASE / "faiss_child_index"
PARENT_STORE_PATH = BASE / "parent_store.pkl"
LOGO_PATH = BASE / "helper" / "images" / "uni_logo.png"
LOG_DIR = BASE / "chat_logs"
LOG_DIR.mkdir(exist_ok=True)

# Prompt (in different file because it is long)
BASE_RULES = pathlib.Path(BASE / "prompts" / "base_rules.md").read_text(encoding="utf-8").strip()