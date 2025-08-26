import ssl
import smtplib
from email.message import EmailMessage
import streamlit as st
from typing import Optional

def send_support_mail(subject: str, plain_body: str, html_body: Optional[str] = None) -> None:
    # Get email settings from Streamlit secrets (must exist in .streamlit/secrets.toml)
    cfg = st.secrets["EMAIL"]

    # Create new email object
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = cfg["SMTP_USER"]  # Sender address
    msg["To"] = cfg["SUPPORT_TO"]   # Receiver address
    msg.set_content(plain_body)

    # If we also have HTML, add it as an alternative version
    if html_body:
        msg.add_alternative(html_body, subtype="html")

    # Read server name and port, port is stored as string so we convert to int
    server, port = cfg["SMTP_SERVER"], int(cfg["SMTP_PORT"])
    if port == 465:
        context = ssl.create_default_context()
        with smtplib.SMTP_SSL(server, port, context=context) as smtp:
            smtp.login(cfg["SMTP_USER"], cfg["SMTP_PASS"])  # Log in to server
            smtp.send_message(msg)                          # Send the email
    else:
        # in case of other ports
        context = ssl.create_default_context()
        with smtplib.SMTP(server, port) as smtp:
            smtp.starttls(context=context)
            smtp.login(cfg["SMTP_USER"], cfg["SMTP_PASS"])
            smtp.send_message(msg)