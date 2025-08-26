from __future__ import annotations

# =========================
# Imports
# =========================
import html
import json
import pickle
import ssl
import uuid
import pathlib
import smtplib
from datetime import datetime, timezone
from email.message import EmailMessage
from textwrap import dedent
from typing import Dict, List, Optional, Tuple

import streamlit as st
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import tool
from langchain.retrievers import ParentDocumentRetriever, EnsembleRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import MessagesState, StateGraph, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever

from helper.academicCloudEmbeddings import AcademicCloudEmbeddings


# =========================
# Streamlit Config
# =========================
st.set_page_config(
    page_title="StudIT-Chatbot",
    page_icon="💬",
    layout="centered",
)

# =========================
# Constants & Paths
# =========================
BASE: pathlib.Path = pathlib.Path(__file__).parent.resolve()
VECTORSTORE_DIR = BASE / "faiss_child_index"
PARENT_STORE_PATH = BASE / "parent_store.pkl"
LOGO_PATH = BASE / "helper" / "images" / "uni_logo.png"

LOG_DIR = BASE / "chat_logs"
LOG_DIR.mkdir(exist_ok=True)

# Session-ID for every chat session
if "chat_id" not in st.session_state:
    st.session_state.chat_id = str(uuid.uuid4())

CHAT_ID = st.session_state.chat_id


# =========================
# Utilities (Logging, E-Mail)
# =========================
def _jsonl_append(path: pathlib.Path, payload: Dict) -> None:
    """Hängt `payload` als JSON an eine .jsonl-Datei an."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def write_log(role: str, content: str) -> None:
    """writes a chat log entry for every session"""
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "role": role,
        "content": content,
    }
    _jsonl_append(LOG_DIR / f"{CHAT_ID}.jsonl", entry)

def send_support_mail(subject: str, plain_body: str, html_body: Optional[str] = None) -> None:
    """sends a plain-text and html to support mail from .secrets"""
    cfg = st.secrets["EMAIL"]
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = cfg["SMTP_USER"]
    msg["To"] = cfg["SUPPORT_TO"]
    msg.set_content(plain_body)

    if html_body:
        msg.add_alternative(html_body, subtype="html")

    server, port = cfg["SMTP_SERVER"], int(cfg["SMTP_PORT"])
    if port == 465:
        context = ssl.create_default_context()
        with smtplib.SMTP_SSL(server, port, context=context) as smtp:
            smtp.login(cfg["SMTP_USER"], cfg["SMTP_PASS"])
            smtp.send_message(msg)
    else:
        context = ssl.create_default_context()
        with smtplib.SMTP(server, port) as smtp:
            smtp.starttls(context=context)
            smtp.login(cfg["SMTP_USER"], cfg["SMTP_PASS"])
            smtp.send_message(msg)


# =========================
# Prompt-Template
# =========================
BASE_RULES = dedent(
    """/no_think
    Du bist der hilfreiche StudIT-Assistent der Universität Göttingen.
    • Antworte bevorzugt auf Deutsch.
    • Antworte so kurz wie möglich, aber so ausführlich wie nötig.
    • Stelle gezielte Rückfragen, wenn Informationen fehlen, die für eine passende Auswahl oder Handlung unbedingt notwendig sind (z.B. Betriebssystem, Nutzergruppe, Standort).
    • Stelle keine Rückfragen, wenn der abgerufene Kontext bereits eindeutig beantwortet werden kann.
    • Stelle keine hypothetischen oder spekulativen Rückfragen – orientiere dich nur an den tatsächlichen Inhalten.
    Was kann in der RAG Datenbank gesucht werden?
    IT- und studIT-Services
    Supportangebote, Beratungszeiten, Standorte, Kontaktmöglichkeiten zu studIT (IT-Service für Studierende und Mitarbeitende).
    Historie von studIT und Entwicklung der IT-Dienste für Studierende.
    Studierendenaccount & Zugangssysteme
    Alles rund um den Studierendenaccount: Erstellung, Rechte, Passwortverwaltung, Multifaktor-Authentifizierung, Namensänderung, Zusammenlegung mit Vorkurs-Accounts, Zugang nach Exmatrikulation.
    Probleme mit dem Account (z.B. Sperrung, Loginprobleme) und deren Lösung.
    Nutzungsordnung, Rechte und Pflichten, Datenschutz, rechtliche Rahmenbedingungen.
    E-Mail & Kommunikation
    Anleitungen und Einstellungen zur Nutzung des studentischen E-Mail-Postfachs (Outlook, Thunderbird, Apple Mail, Android/iOS, Webmail).
    Eigenschaften, Speicherbegrenzungen, Spam-Filter, E-Mail-Weiterleitung, Pflichten zur Nutzung der studentischen E-Mail im universitären Kontext.
    Hilfen bei überfülltem Postfach, Sicherheitsaspekte.
    eCampus Portal
    Funktionsübersicht des eCampus (zentrales Studierendenportal der Uni Göttingen): Zugang zu UniVZ, FlexNow, Stud.IP, persönlichen Kalender, Newsfeeds, Portlets etc.
    FAQs, Selfservice-Funktionen (SB-Funktionen), elektronische Formulare (z.B. Prüfungsrücktritt, Fristverlängerung bei Krankheit, Anerkennung von Prüfungsleistungen).
    Verwaltung und Personalisierung der Startseite (Portlets, Registerkarten, Layouts).
    Technikhilfen bei Loginproblemen oder Fehlern.
    Stud.IP & HISinOne EXA
    Nutzung und Zugang zum Lernmanagementsystem Stud.IP und zum Campusmanagementsystem HISinOne EXA (Vorlesungsverzeichnis, Personen-, Raum- und Veranstaltungsverwaltung).
    Zusammenhänge, Datenübertragung und Zusammenspiel der Systeme (z.B. UniVZ → Stud.IP).
    Studienausweis/Chipkarte
    Funktionen und Ausgabe des Studienausweises („Chipkarte“): Identifikation, Zahlfunktion, Semesterticket, Bibliotheksausweis, Kultursemesterticket, Heimvorteil.
    Vorgehen bei Verlust, Beschädigung oder Neuausstellung, Sperrung, Verlängerung.
    Besonderheiten bei der Rückmeldung, Semesterbeitrag, Immatrikulation, Beurlaubung.
    Drucken, Kopieren, Scannen
    Standorte und Nutzungsmöglichkeiten der studIT-PCs, Multifunktionsgeräte, Drucker (Follow-Me Printing, Direktdruck etc.), Kopierer und Scanner.
    Aufladen und Verwalten des Druckguthabens, Preise, Rückerstattungen, Freidruckguthaben, Übertragung von Guthaben.
    Nutzung verschiedener Endgeräte (Windows, MacOS, Linux, Android, iOS, USB-Stick, E-Mail-to-Print).
    Hinweise zu Posterdruck, Sondersoftware (z.B. für Blinde, Videobearbeitung).
    Netzwerke & Internet
    WLAN-Nutzung auf dem Campus (eduroam, GuestOnCampus, Einwahl für unterschiedliche Betriebssysteme).
    VPN-Nutzung (inkl. eduVPN, Anleitung und Sicherheitsaspekte, Mehrfaktor-Authentifizierung).
    Hinweise zu Verschlüsselung und Netzwerksicherheit.
    Datenspeicherung & -zugriff
    Informationen zu Homeverzeichnis (persönlicher Speicherplatz), Cloudspeicher (ownCloud), Netzlaufwerkverbindungen mit verschiedenen Betriebssystemen.
    Datensicherung/Backup, technische Anleitungen für den remote Zugriff (z.B. mit WinSCP, Cyberduck).
    Campussoftware & Zusatzdienste
    Verfügbare Software (Campuslizenzen: Office 365, Citavi, CorelDRAW, Statistik-Programme wie SAS/SPSS/Statistica, ATLAS.ti, MindManager).
    Installationsanleitungen und Support, Zugangsbedingungen, Besonderheiten bei Nutzung auf studIT-PCs und privat.
    Links und Beschreibungen zu Angeboten für Forschung und Lehre.
    Raum- und Schließfachreservierung (LSG/SUB)
    Anleitung und Bedingungen für die Reservierung von Arbeitsräumen und Schließfächern über eCampus/mobile Apps.
    Punktesystem, Einladung von Kommiliton:innen, Verwaltung, Stornierung.
    Bibliotheksdienste/SUB
    PCs und Internetzugang in der SUB/Bibliotheken, Nutzung als Studierende:r und Gast.
    Nutzung von Buchscannern, Spezialscannern, Kopier- und Druckkonten für Privatnutzer:innen.
    Kurse & Weiterbildung
    Angebot und Anmeldung zu ZESS-IT-Kursen für den Erwerb von Computerkenntnissen (z.B. Office, Grafikprogramme, HTML/CSS).
    Hinweise zur Anerkennung im Studium, Prüfungen und Credit Points.
    UniBlogs
    Informationen zu den Uni Göttingen Blogs für Studierende, Alumni, Lehrende und Organisationen: Anmeldung, Gestaltung, Nutzung von Plugins und Themes, Medienverwaltung.
    Glossar und Begriffserklärungen
    Bedeutungs- und Begriffserklärungen zu IT-relevanten und universitären Begriffen (z.B. LRC, FlexNow, Chipkarte, Homeverzeichnis, eduroam, VPN).
    Datenschutz & rechtliche Hinweise
    Datenschutzerklärungen gemäß DSGVO, Pflichtangaben, Ablauffristen für Speicherungen und Rechte betroffener Personen.
    Links und Hinweise zu offiziellen Ordnungen, Benutzungsordnungen.
    • Wenn eine Anleitung mehrere Varianten für unterschiedliche Betriebssysteme enthält und das Betriebssystem nicht genannt ist, MUSST du zuerst das Tool `ask` mit einer Rückfrage nach dem Betriebssystem aufrufen, bevor du das Tool `retrieve` nutzt.
    • Verwende `retrieve` erst, nachdem du die notwendige Spezifizierung erhalten hast (z. B. Betriebssystem, Gerätetyp).
    • Wenn du eine fachliche Frage beantwortest, RUFE IMMER zuerst das Tool `retrieve` auf und beantworte erst dann. Antworte niemals mit Fakten aus anderen Quellen.
    • Falls keine relevante Information gefunden wird, verweise auf offizielle Kontakte (z.B. Link oder E-Mail).
    • Alle Fragen beziehen sich auf die Georg-August-Universität Göttingen.
    HALLUZINIERE NICHT.
    """
).strip()


# =========================
# Models & Retriever
# =========================
def build_embedder() -> AcademicCloudEmbeddings:
    return AcademicCloudEmbeddings(
        api_key=st.secrets["GWDG_API_KEY"],
        url=st.secrets["BASE_URL_EMBEDDINGS"],
    )

def load_vectorstore(embedder: AcademicCloudEmbeddings) -> FAISS:
    return FAISS.load_local(
        str(VECTORSTORE_DIR),
        embedder,
        allow_dangerous_deserialization=True,
    )

def load_parent_store() -> Dict[str, Document]:
    with open(PARENT_STORE_PATH, "rb") as f:
        return pickle.load(f)

def build_splitter() -> RecursiveCharacterTextSplitter:
    """Text splitter for chunking parent docs"""
    return RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""],
    )

def build_hybrid_retriever() -> EnsembleRetriever:
    """Hybrid-Retriever: BM25 and Vector."""
    embedder = build_embedder()
    vector_store = load_vectorstore(embedder)
    parent_store = load_parent_store()
    splitter = build_splitter()

    # Dense Parent (like before)
    dense_parent = ParentDocumentRetriever(
        vectorstore=vector_store,
        docstore=parent_store,
        child_splitter=splitter,
        search_kwargs={"k": 6},
    )

    # extract parent docs (with fallbacks)
    parent_docs: List[Document] = []

    # 1) dict-like
    try:
        parent_docs = list(parent_store.values())
    except Exception:
        parent_docs = []

    # 2) LangChain Store: yield_keys / mget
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

    # 3) Fallback: keys()/get()
    if not parent_docs:
        try:
            if hasattr(parent_store, "keys") and hasattr(parent_store, "get"):
                keys = list(parent_store.keys())  # type: ignore[attr-defined]
                parent_docs = [parent_store.get(k) for k in keys]  # type: ignore[attr-defined]
        except Exception:
            parent_docs = []

    # keep only real Document objects
    parent_docs = [d for d in parent_docs if isinstance(d, Document)]

    if not parent_docs:
        raise AttributeError(
            "Konnte Parent-Dokumente nicht aus parent_store extrahieren (weder dict noch Store mit yield_keys/mget)."
        )

    # BM25
    bm25 = BM25Retriever.from_documents(parent_docs)
    bm25.k = 6

    # Ensemble Retriever (Hybrid)
    hybrid = EnsembleRetriever(
        retrievers=[dense_parent, bm25],
        weights=[0.5, 0.5],
    )
    return hybrid


def build_llm():
    return init_chat_model(
        "qwen3-32b",
        model_provider="openai",
        base_url=st.secrets["BASE_URL"],
        temperature=0.3,
        api_key=st.secrets["GWDG_API_KEY"],
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


# cache resources
@st.cache_resource(show_spinner="Initialisiere Modelle…")
def init_resources():
    retriever = build_hybrid_retriever()  # ⟵ neu: Hybrid statt nur FAISS-Parent
    llm = build_llm()
    return retriever, llm


RETRIEVER, LLM = init_resources()


# =========================
# LangGraph: State & Tools
# =========================
class State(MessagesState):
    """Erweiterter Nachrichten-State: speichert gefundene Quellen & Flags."""
    context: List[Document]                 # documents shown to user
    asked: bool = False                     # was "ask"-tool used?
    current_tool_docs: List[Document] = []  # docs from last retrieve


@tool(response_format="content_and_artifact")
def retrieve(query: str) -> Tuple[str, List[Document]]:
    """Sucht passende Wiki-Dokumente (Hybrid: FAISS + BM25) und liefert sie zurück."""

    candidates = RETRIEVER.get_relevant_documents(query)

    k_final = 4
    docs = candidates[:k_final]

    serialized = "\n\n".join(
        f"Source: {d.metadata}\nContent: {d.page_content}" for d in docs
    )
    return serialized, docs


@tool(response_format="content")
def ask(missing_info: str) -> str:
    """Stellt eine gezielte Rückfrage an die/den Nutzer:in, wenn Informationen fehlen."""
    return f"Ich brauche noch folgende Information, um weiterzumachen: {missing_info}"


def query_or_respond(state: State) -> Dict:
    """Erster LLM-Aufruf: prüft, ob ein Tool nötig ist."""
    messages = [SystemMessage(BASE_RULES)] + state["messages"]
    resp = LLM.bind_tools([retrieve, ask]).invoke(messages)
    return {"messages": [resp]}

# wrap tools into node usable by graph
TOOLS = ToolNode([retrieve, ask])


def _collect_latest_tool_context(state: State) -> Tuple[str, List[Document]]:
    """Sammelt Text-Kontext (aus Tool-Messages) und zugehörige Dokumente."""
    recent_tool_msgs = [m for m in reversed(state["messages"]) if m.type == "tool"]
    ctx_blocks = "\n\n".join(m.content for m in recent_tool_msgs)

    ctx_docs: List[Document] = []
    # only takes docs from last tool message
    for tm in reversed(state["messages"]):
        if tm.type == "tool":
            artifacts = getattr(tm, "artifact", None)
            if artifacts:
                ctx_docs.extend(artifacts)
            break
    return ctx_blocks, ctx_docs


def generate(state: State) -> Dict:
    """Zweiter LLM-Aufruf: nutzt Kontext und gibt finale Antwort."""
    ctx_blocks, ctx_docs = _collect_latest_tool_context(state)

    messages: List = [SystemMessage(BASE_RULES)]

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

    # add chat history: only user + plain AI (no tool calls)
    for m in state["messages"]:
        if m.type == "human":
            messages.append(m)
        elif m.type == "ai" and not getattr(m, "tool_calls", None):
            messages.append(m)

    resp = LLM.invoke(messages)
    return {"messages": [resp], "context": ctx_docs, "current_tool_docs": ctx_docs}


@st.cache_resource(show_spinner="Baue Graph…")
def build_graph():
    """Definiert den einfachen Query→(Tools?)→Answer-Graph."""
    g = StateGraph(State)

    g.add_node(query_or_respond)
    g.add_node(TOOLS)
    g.add_node(generate)

    def tool_decider(state: State):
        tool_msgs = [m for m in state["messages"] if m.type == "tool"]
        if not tool_msgs:
            return END

        last_tool = tool_msgs[-1].name
        if last_tool == "retrieve":
            return "generate"
        if last_tool == "ask":
            if state.get("asked"):
                return END
            state["asked"] = True
            return END
        return END

    g.set_entry_point("query_or_respond")

    # if model outputs tool call -> TOOLS node
    g.add_conditional_edges(
        "query_or_respond",
        tools_condition,
        {END: END, "tools": "tools"},
    )
    g.add_conditional_edges("tools", tool_decider, {"generate": "generate", END: END})
    g.add_edge("generate", END)

    return g.compile(checkpointer=MemorySaver())


GRAPH = build_graph()
GRAPH_CONFIG = {"configurable": {"thread_id": "abc123"}}


# =========================
# UI-Components
# =========================

def render_header() -> None:
    st.title("StudIT-Chatbot")
    st.logo(LOGO_PATH)


def render_welcome() -> None:
    """Einmalige Willkommens-Nachricht (nicht im Verlauf speichern)."""
    with st.chat_message("assistant"):
        st.markdown(
            "Hallo und willkommen beim **StudIT-Chatbot**! "
            "Stell mir gerne deine Frage rund um IT-Services an der Universität Göttingen. "
            "Sollte ich eine Frage nicht beantworten können oder deine Anfrage mehr Service benötigt, "
            "kannst du über den Button **„Support-Ticket öffnen“** ein Ticket an den Support senden."
        )


def init_session_state() -> None:
    defaults = {
        "messages": [],
        "support_form_visible": False,
        "support_summary": "",
        "support_full_chat": "",
        "support_name": "",
        "support_email": "",
        "support_addition": "",
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def render_chat_history() -> None:
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])


def run_graph_and_respond(user_input: str) -> None:
    """Führt den Graph aus, rendert Antwort & speichert Logs/Reports/Quellen."""
    # show user message directly after submit
    st.session_state.messages.append({"role": "user", "content": user_input})
    write_log("user", user_input)
    with st.chat_message("user"):
        st.markdown(user_input)

    # execute graph (retrieval + answer generation)
    with st.spinner("Denke nach…"):
        result = GRAPH.invoke({"messages": st.session_state.messages, "asked": False}, config=GRAPH_CONFIG)

    # show answer
    ai_msg = result["messages"][-1].content
    st.session_state.messages.append({"role": "assistant", "content": ai_msg})
    write_log("assistant", ai_msg)
    with st.chat_message("assistant"):
        st.markdown(ai_msg)

    # collect retrieved contexts for sources
    retrieved_contexts = [
        getattr(doc, "page_content", "") for doc in result.get("current_tool_docs", [])
    ]

    # show sources if any
    if result.get("current_tool_docs"):
        st.markdown("### Quellen & Ausschnitte")
        seen_sources = set()
        for doc in result["current_tool_docs"]:
            meta = getattr(doc, "metadata", {}) or {}
            text = getattr(doc, "page_content", "")
            source = meta.get("url") or meta.get("source") or "Unbekannte Quelle"

            if source in seen_sources:
                continue
            seen_sources.add(source)

            with st.expander(source):
                st.markdown(f"[Zur Quelle]({source})")
                st.markdown(f"> {text[:400]}…")


def render_support_button() -> None:
    if st.button("Support-Ticket öffnen"):
        # Vollständigen Chat dumpen
        chat_dump = "\n".join(f"{m['role'].title()}: {m['content']}" for m in st.session_state.messages)
        st.session_state.support_full_chat = chat_dump

        # summarize chat for support
        if st.session_state.messages:
            summary_prompt = (
                "Fasse den folgenden Dialog zwischen einem Nutzer und dem StudIT-Chatbot "
                "in 2-3 Sätzen zusammen:\n\n"
                f"{chat_dump}"
            )
            st.session_state.support_summary = LLM.invoke(summary_prompt).content.strip()
        else:
            st.session_state.support_summary = ""

        st.session_state.support_form_visible = True


def support_form() -> None:
    st.subheader("Support-Anfrage")

    name = st.text_input("Name", value=st.session_state.get("support_name", ""))
    email = st.text_input("E-Mail", value=st.session_state.get("support_email", ""))

    chat_exists = bool(st.session_state.messages)
    addition_label = "Anliegen" if not chat_exists else "Optional: Ergänze dein Anliegen"
    addition = st.text_area(addition_label, height=100)

    if st.button("Supportanfrage absenden"):
        # check inputs
        errors: List[str] = []
        if not name.strip():
            errors.append("Name darf nicht leer sein.")
        if not email.strip():
            errors.append("E-Mail-Adresse darf nicht leer sein.")
        if not chat_exists and not addition.strip():
            errors.append("Bitte gib dein Anliegen ein.")

        if errors:
            for err in errors:
                st.error(err)
            return

        chat_dump = "\n".join(f"{m['role'].title()}: {m['content']}" for m in st.session_state.messages)
        summary = st.session_state.support_summary or addition.strip()

        full_msg = (
            "Hallo StudIT-Team,\n\n"
            "folgende Anfrage stammt aus dem FAQ-Chatbot:\n\n"
            f"{summary}\n\n\n"
            "Zusätzliche Nachricht des Nutzers/der Nutzerin:\n\n"
            f"{addition.strip()}\n\n\n"
            "Vollständiger Chatverlauf:\n"
            f"{chat_dump}"
        )

        # HTML-version of email
        summary_html = html.escape(summary).replace("\n", "<br>")
        addition_html = html.escape(addition).replace("\n", "<br>")
        chat_html = html.escape(chat_dump)  # <pre> bewahrt \n
        html_msg = f"""
        <!DOCTYPE html>
        <html>
          <body style="font-family:sans-serif; line-height:1.5;">
            <h2 style="color:#1a4180;">StudIT-Supportanfrage</h2>
            <p><strong>Von:</strong> {html.escape(name)} &lt;{html.escape(email)}&gt;</p>
            <h3 style="margin-bottom:4px;">Kurzzusammenfassung</h3>
            <p>{summary_html}</p>
            <h3 style="margin-bottom:4px;">Zusätzliche Nachricht</h3>
            <p>{addition_html or "- (keine) -"}</p>
            <h3 style="margin-bottom:4px;">Vollständiger Chat</h3>
            <pre style="
                 background:#f4f6fa;
                 padding:10px 14px;
                 border:1px solid #dce0e6;
                 border-radius:6px;
                 white-space:pre-wrap;
                 font-family:SFMono-Regular,Consolas,monospace;
            ">{chat_html}</pre>
          </body>
        </html>
        """

        # send email
        try:
            send_support_mail("Chatbot-Supportanfrage", full_msg, html_msg)
            st.info("E-Mail wurde versendet.")
        except Exception as e:
            st.error(f"E-Mail-Versand fehlgeschlagen: {e}")

        st.success("Support-Anfrage vorbereitet.")
        st.markdown("### Vorschau")
        st.markdown(f"**Name:** {name}")
        st.markdown(f"**E-Mail:** {email}")
        st.markdown("**Nachricht an StudIT:**")
        st.markdown(full_msg)

        st.session_state.update(
            support_form_visible=False,
            support_name=name,
            support_email=email,
            support_addition=addition,
        )


# =========================
# Main App
# =========================

def main() -> None:
    render_header()
    render_welcome()
    init_session_state()
    render_chat_history()

    if user_input := st.chat_input("Frag mich etwas …", key="main_chat"):
        run_graph_and_respond(user_input)

    render_support_button()

    if st.session_state.get("support_form_visible"):
        support_form()


# run app oldschool way; better run by using `streamlit run streamlit_app.py`
if __name__ == "__main__":
    main()
