from typing import Dict, List, Tuple
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.documents import Document
from langchain_core.tools import tool
from textwrap import dedent
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from langchain.retrievers import ContextualCompressionRetriever as _CCR

from retrieval import RETRIEVER, LLM
from config import BASE_RULES
from graph_state_class import State

@tool(response_format="content_and_artifact")
def retrieve(query: str) -> Tuple[str, List[Document]]:
    """Sucht passende Wiki-Dokumente (Hybrid: FAISS + BM25) und liefert sie zurück."""
    # get docs that match the prompt
    candidates = RETRIEVER.get_relevant_documents(query)
    # If retriever is a compression wrapper keep all, else keep first 4
    docs = candidates if isinstance(RETRIEVER, _CCR) else candidates[:4]
    # Make one big string we can show the model
    serialized = "\n\n".join(
        f"Source: {d.metadata}\nContent: {d.page_content}" for d in docs
    )
    # return both the text and the raw docs
    return serialized, docs

@tool(response_format="content")
def ask(missing_info: str) -> str:
    """Stellt eine gezielte Rückfrage an die/den Nutzer:in, wenn Informationen fehlen."""
    return f"Ich brauche noch folgende Information, um weiterzumachen: {missing_info}"

def query_or_respond(state: State) -> Dict:
    # start with system rules + all messages so far
    messages = [SystemMessage(BASE_RULES)] + state["messages"]
    # bind tools -> model will know them and can choose
    resp = LLM.bind_tools([retrieve, ask]).invoke(messages)
    # return new AI message and add to State
    return {"messages": [resp]}

# Node that can run any tool calls
TOOLS = ToolNode([retrieve, ask])

def _collect_latest_tool_context(state: State):
    # grab recent tool messages
    recent_tool_msgs = [m for m in reversed(state["messages"]) if m.type == "tool"]
    # join contexts of tool messages
    ctx_blocks = "\n\n".join(m.content for m in recent_tool_msgs)
    # collect docs from recent tool messages (if any)
    ctx_docs: List[Document] = []
    for tm in reversed(state["messages"]):
        if tm.type == "tool":
            artifacts = getattr(tm, "artifact", None)
            if artifacts:
                ctx_docs.extend(artifacts)
            break
    return ctx_blocks, ctx_docs

def generate(state: State) -> Dict:
    # get last tool outputs (text + docs)
    ctx_blocks, ctx_docs = _collect_latest_tool_context(state)
    # start fresh message list with system rules
    messages: List = [SystemMessage(BASE_RULES)]
    # if blocks were retrieved, add AI helper message
    if ctx_blocks:
        messages.append(
            AIMessage(
                content=dedent(
                    f"""
                    Antworte **ausschließlich basierend auf den folgenden Abschnitten**.
                    Nutze möglichst wörtliche Formulierungen und gib **keine Informationen wieder**, die **nicht explizit** in den Abschnitten genannt werden.
                    **Erfinde keine zusätzlichen Informationen.**

                    Abschnitte:

                    {ctx_blocks}
                    """
                ).strip()
            )
        )
    # add only user messages and plain AI answers (no tool call messages)
    for m in state["messages"]:
        if m.type == "human":
            messages.append(m)
        elif m.type == "ai" and not getattr(m, "tool_calls", None):
            messages.append(m)
    # let LLM write answer based on human and AI messages
    resp = LLM.invoke(messages)
    # store answer and context docs in state
    return {"messages": [resp], "context": ctx_docs, "current_tool_docs": ctx_docs}

def build_graph():
    # create new graph using State class
    g = StateGraph(State)
    # add nodes (steps)
    g.add_node(query_or_respond)
    g.add_node(TOOLS)
    g.add_node(generate)

    # decide what to do after tool run
    def tool_decider(state: State):
        # all tool messages
        tool_msgs = [m for m in state["messages"] if m.type == "tool"]
        # no tool messages -> end
        if not tool_msgs:
            return END
        # after retrieve -> generate answer
        last_tool = tool_msgs[-1].name
        if last_tool == "retrieve":
            return "generate"
        if last_tool == "ask":
            # only ask once, then end
            if state.get("asked"):
                return END
            # mark that we asked now and end
            state["asked"] = True
            return END
        return END

    # first step
    g.set_entry_point("query_or_respond")
    # decide if tools should be run
    g.add_conditional_edges("query_or_respond", tools_condition, {END: END, "tools": "tools"})
    # after tools decide what to do
    g.add_conditional_edges("tools", tool_decider, {"generate": "generate", END: END})
    # after generater we are done
    g.add_edge("generate", END)
    return g.compile(checkpointer=MemorySaver())

# build the graph
GRAPH = build_graph()
# dont really understand but this was needed to avoid errors
GRAPH_CONFIG = {"configurable": {"thread_id": "abc123"}}