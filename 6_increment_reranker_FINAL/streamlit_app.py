from __future__ import annotations
import streamlit as st
from ui import (
    render_header,          # logo and title
    render_welcome,         # welcome text
    init_session_state,     # session variables
    render_chat_history,    # past user and bot messages
    run_graph_and_respond,  # retrieval and answer graph
    render_support_button,  # button for support form
    support_form,           # support form
)

# basig page info
st.set_page_config(
    page_title="StudIT-Chatbot",
    page_icon="💬",
    layout="centered",
)

def main():
    render_header()         # show header at top
    render_welcome()        # show intro text
    init_session_state()    # make sure state exists
    render_chat_history()   # show past messages

    # Chat input box (return text if user submits)
    if user_input := st.chat_input("Frag mich etwas …", key="main_chat"):
        # run graph (retrieval + answer) and respond
        run_graph_and_respond(user_input)
    # show button for support form
    render_support_button()
    # if user clicked button, show support form
    if st.session_state.get("support_form_visible"):
        support_form()

# run app oldschool way
# better run by using `streamlit run streamlit_app.py`
if __name__ == "__main__":
    main()