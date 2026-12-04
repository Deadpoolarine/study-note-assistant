"""Streamlit screen. Start the API first, then run: streamlit run app.py"""
import os
import re
from urllib.parse import quote

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")


def plain(text: str) -> str:
    """Escape Markdown, so text from a PDF or model cannot add links or remote images."""
    return re.sub(r"([\\`*_{}\[\]<>()#+\-.!|$~:])", r"\\\1", text)


def call_api(method: str, path: str, **kwargs):
    try:
        response = requests.request(method, API_URL + path, timeout=600, **kwargs)
    except requests.RequestException:
        return None, f"Cannot reach the API at {API_URL}. Is it running?"
    try:
        body = response.json()
    except ValueError:
        return None, f"The API returned error {response.status_code}."
    if response.status_code >= 400:
        return None, str(body.get("detail", body))
    return body, None


st.set_page_config(page_title="Study Notes Assistant", layout="wide")
st.title("Study Notes Assistant")
st.caption("Answers can be wrong. Check the cited page before relying on one.")

with st.sidebar:
    st.header("Your notes")
    files = st.file_uploader("Upload typed PDFs", type=["pdf"], accept_multiple_files=True)
    if st.button("Add to notes", disabled=not files):
        for item in files:
            with st.spinner(f"Reading {item.name}..."):
                body, error = call_api("POST", "/upload",
                                       files={"file": (item.name, item.getvalue(), "application/pdf")})
            if error:
                st.error(f"{plain(item.name)}: {plain(error)}")
                continue
            st.success(f"{plain(body['file_name'])}: {body['status'].replace('_', ' ')} ({body['chunks']} chunks)")
            if body.get("pages_without_text"):
                st.warning(f"No text on pages {body['pages_without_text']}. Those pages cannot be searched.")
        # Earlier answers may be out of date once the notes change.
        st.session_state.pop("result", None)

    documents, error = call_api("GET", "/documents")
    if error:
        st.error(plain(error))
        st.stop()
    for document in documents:
        st.write(f"{plain(document['file_name'])} ({document['pages']} pages with text)")
        if st.button("Remove", key=f"remove-{document['file_name']}"):
            _, error = call_api("DELETE", f"/documents/{quote(document['file_name'], safe='')}")
            if error:
                st.error(plain(error))
            else:
                st.session_state.pop("result", None)
                st.rerun()

with st.form("ask"):
    question = st.text_input("Ask a question about your notes", max_chars=1000)
    submitted = st.form_submit_button("Ask")

if submitted:
    st.session_state.pop("result", None)
    if not question.strip():
        st.warning("Type a question.")
    elif not documents:
        st.warning("Upload at least one PDF first.")
    else:
        with st.spinner("Searching your notes..."):
            body, error = call_api("POST", "/ask", json={"question": question})
        if error:
            st.error(plain(error))
        else:
            st.session_state["result"] = (question, body)

if "result" in st.session_state:
    asked, result = st.session_state["result"]
    st.subheader("Answer")
    st.caption(plain(asked))
    if not result["found"]:
        st.info(result["answer"])
    else:
        st.markdown(plain(result["answer"]))
        if result["warning"]:
            st.warning(result["warning"])
        cited = [s for s in result["sources"] if s["cited"]]
        if cited:
            st.subheader("Source pages")
            for source in cited:
                st.markdown(f"**{source['label']}**: {plain(source['file_name'])}, PDF page {source['page']}")

    if result["sources"]:
        st.subheader("Retrieved text" if result["found"] else "Closest passages (not enough to answer)")
        for source in result["sources"]:
            title = f"{source['label']}: {plain(source['file_name'])}, page {source['page']} (score {source['score']:.2f})"
            with st.expander(title):
                st.markdown(plain(source["text"]))
