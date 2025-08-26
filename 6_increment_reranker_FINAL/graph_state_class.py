from langgraph.graph import MessagesState
from langchain_core.documents import Document
from typing import List

class State(MessagesState):
    # List of docs retrieved for answering the prompt
    context: List[Document]
    # was the "ask"-tool already used?
    asked: bool = False
    # docs related to current tool use
    current_tool_docs: List[Document] = []