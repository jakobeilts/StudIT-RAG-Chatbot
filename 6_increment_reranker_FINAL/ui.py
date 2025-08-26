import html
import streamlit as st
from typing import List
from email_utils import send_support_mail
from logging_utils import write_log, save_rag_report
from graph_tools_and_build import GRAPH, GRAPH_CONFIG
from retrieval import LLM
from config import LOGO_PATH
import uuid

def get_chat_id():
    # every chat has its own id, stored in session state
    if "chat_id" not in st.session_state:
        st.session_state.chat_id = str(uuid.uuid4())
    return st.session_state.chat_id

def render_header():
    # render page title and logo
    st.title("StudIT-Chatbot")
    st.logo(LOGO_PATH)

def render_welcome():
    # render welcome message
    with st.chat_message("assistant"):
        st.markdown(
            "Hallo und willkommen beim **StudIT-Chatbot**! "
            "Stell mir gerne deine Frage rund um IT-Services an der Universität Göttingen. "
            "Sollte ich eine Frage nicht beantworten können oder deine Anfrage mehr Service benötigt, "
            "kannst du über den Button **„Support-Ticket öffnen“** ein Ticket an den Support senden."
        )

def init_session_state():
    # ensure session state variables exist
    defaults = {
        "messages": [],                 # list of chat messages
        "support_form_visible": False,  # is support form open?
        "support_summary": "",          # summary of chat for support
        "support_full_chat": "",        # full chat dump for support
        "support_name": "",             # user's name
        "support_email": "",            # user's email
        "support_addition": "",         # additional message from user
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)

def render_chat_history():
    # show all messages in chat history (chat bubbles in UI)
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

def run_graph_and_respond(user_input: str):
    # run the graph (retrieval + answer) and respond in chat
    chat_id = get_chat_id()
    st.session_state.messages.append({"role": "user", "content": user_input})
    write_log(chat_id, "user", user_input)

    # show user message directly after submit
    with st.chat_message("user"):
        st.markdown(user_input)

    # run graph (retrieval + answer generation)
    with st.spinner("Denke nach…"):
        result = GRAPH.invoke({"messages": st.session_state.messages, "asked": False}, config=GRAPH_CONFIG)

    # get LLM answer from result
    ai_msg = result["messages"][-1].content
    st.session_state.messages.append({"role": "assistant", "content": ai_msg})
    write_log(chat_id, "assistant", ai_msg)

    # show LLM answer in chat UI (chat bubble)
    with st.chat_message("assistant"):
        st.markdown(ai_msg)

    # collect context
    retrieved_contexts = [getattr(doc, "page_content", "") for doc in result.get("current_tool_docs", [])]
    save_rag_report(user_input=user_input, response=ai_msg, retrieved_contexts=retrieved_contexts)

    # if retrieve tool was used, show sources
    if result.get("current_tool_docs"):
        st.markdown("### Quellen & Ausschnitte")
        seen_sources = set()
        for doc in result["current_tool_docs"]:
            meta = getattr(doc, "metadata", {}) or {}
            text = getattr(doc, "page_content", "")
            source = meta.get("url") or meta.get("source") or "Unbekannte Quelle"
            # dont repeat sources
            if source in seen_sources:
                continue
            seen_sources.add(source)
            with st.expander(source):
                st.markdown(f"[Zur Quelle]({source})")
                st.markdown(f"> {text[:400]}…")

def render_support_button():
    # button for opening support form
    if st.button("Support-Ticket öffnen"):
        chat_dump = "\n".join(f"{m['role'].title()}: {m['content']}" for m in st.session_state.messages)
        st.session_state.support_full_chat = chat_dump

        # summarize the chat
        if st.session_state.messages:
            summary_prompt = (
                "Fasse den folgenden Dialog zwischen einem Nutzer und dem StudIT-Chatbot "
                "in 2-3 Sätzen zusammen:\n\n"
                f"{chat_dump}"
            )
            st.session_state.support_summary = LLM.invoke(summary_prompt).content.strip()
        else:
            st.session_state.support_summary = ""

        # show the form
        st.session_state.support_form_visible = True

def support_form():
    # UI for the form
    st.subheader("Support-Anfrage")
    name = st.text_input("Name", value=st.session_state.get("support_name", ""))
    email = st.text_input("E-Mail", value=st.session_state.get("support_email", ""))
    chat_exists = bool(st.session_state.messages)
    addition_label = "Anliegen" if not chat_exists else "Optional: Ergänze dein Anliegen"
    addition = st.text_area(addition_label, height=100)

    # form submit button was clicked
    if st.button("Supportanfrage absenden"):
        errors: List[str] = []

        # some basic validation
        if not name.strip():
            errors.append("Name darf nicht leer sein.")
        if not email.strip():
            errors.append("E-Mail-Adresse darf nicht leer sein.")
        if not chat_exists and not addition.strip():
            errors.append("Bitte gib dein Anliegen ein.")
        if errors:
            # show validation errors
            for err in errors:
                st.error(err)
            return

        # build chat dump
        chat_dump = "\n".join(f"{m['role'].title()}: {m['content']}" for m in st.session_state.messages)
        summary = st.session_state.support_summary or addition.strip()

        # message of the support form
        full_msg = (
            "Hallo StudIT-Team,\n\n"
            "folgende Anfrage stammt aus dem FAQ-Chatbot:\n\n"
            f"{summary}\n\n\n"
            "Zusätzliche Nachricht des Nutzers/der Nutzerin:\n\n"
            f"{addition.strip()}\n\n\n"
            "Vollständiger Chatverlauf:\n"
            f"{chat_dump}"
        )

        # for html version (better formatting)
        summary_html = html.escape(summary).replace("\n", "<br>")
        addition_html = html.escape(addition).replace("\n", "<br>")
        chat_html = html.escape(chat_dump)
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

        # try to send support mail
        try:
            send_support_mail("Chatbot-Supportanfrage", full_msg, html_msg)
            st.info("E-Mail wurde versendet.")
        except Exception as e:
            st.error(f"E-Mail-Versand fehlgeschlagen: {e}")

        # show confirmation and preview (maybe remove preview. its a bit much)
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