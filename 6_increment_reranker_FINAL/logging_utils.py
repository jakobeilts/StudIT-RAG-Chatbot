import json
from datetime import datetime, timezone
from typing import Dict, List
import pathlib
from config import LOG_DIR

def _jsonl_append(path: pathlib.Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        # write one json line (one object per line)
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")

def write_log(chat_id: str, role: str, content: str) -> None:
    # build log entry
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "role": role,
        "content": content,
    }
    # append to log file named after chat_id
    _jsonl_append(LOG_DIR / f"{chat_id}.jsonl", entry)

def save_rag_report(
    user_input: str,
    response: str,
    retrieved_contexts: List[str],
    reference: str = "",
) -> None:
    # Kept as placeholder (does nothing right now)
    _ = {
        "user_input": user_input,
        "reference": reference,
        "retrieved_contexts": retrieved_contexts,
        "response": response,
    }