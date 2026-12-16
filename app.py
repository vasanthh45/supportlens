"""SupportLens local Streamlit entry point."""
import json
import os
import streamlit as st

from src import generation as gen
from src.limits import Budget

st.set_page_config(page_title="SupportLens — RAG-Powered Technical Support Assistant",
                   page_icon=":material/troubleshoot:")


def setting(name, default=""):
    if os.getenv(name):
        return os.environ[name]
    try:
        return st.secrets.get(name, default)
    except FileNotFoundError:
        return default


@st.cache_resource
def resources():
    from src.retrieval import Retriever
    return Retriever()


@st.cache_resource
def budget():
    return Budget(int(setting("SUPPORTLENS_DAILY_LIMIT", 50)))


def generate(messages):
    key = setting("GROQ_API_KEY")
    if not key:
        raise gen.GenerationError("The server needs a Groq API key.")
    budget().reserve()
    return gen.groq_generate(messages, key)


def select(question):
    st.session_state.question = question
    st.session_state.pop("result", None)


def link(source):
    title = source["document_title"]
    heading = source["section_heading"]
    label = title if heading == title else f"{title} · {heading}"
    st.markdown(f"[:material/open_in_new: {label}]({source['source_url']})")


def display(result):
    status = result["status"]
    if status == "error":
        st.error(result["answer"])
    elif status == "unsupported":
        st.info(result["answer"], icon=":material/search_off:")
    else:
        with st.container(key="answer"):
            st.subheader("Answer" if status == "answered" else "Partial answer")
            if status == "partial":
                st.caption("The retrieved sections cover only part of your question.")
            for n, step in enumerate(result["steps"], 1):
                if step["warning"]:
                    st.warning("This operation may interrupt service or erase settings. Back up your configuration and confirm recovery access first.")
                with st.container(key=f"step{n}"):
                    st.text(f"{n}. {step['text']}")
                    for ref in step["sources"]:
                        link(ref)
            st.caption("Check the linked instructions before changing your system.")
    if result["retrieved_chunks"]:
        with st.expander("Retrieved evidence"):
            st.caption("Cosine similarity measures text relevance. It does not measure answer confidence.")
            for chunk in result["retrieved_chunks"]:
                link(chunk)
                st.caption(f"Similarity {chunk['score']:.3f}   ·   {chunk['chunk_id']}")
                st.text(chunk["text"])


examples = {
    "Port setup": "Which ports are assigned to LAN and WAN by default?",
    "Serial console": "What baud rate should I use for the serial console?",
    "Offline gateway": "My gateway is marked offline. What should I check?",
    "Unexpected reboots": "My appliance keeps restarting by itself. What should I check?",
}
try:
    records = json.loads((gen.DATA / "index/metadata.json").read_bytes())["chunks"]
    count = len({c["source_url"].split("#")[0] for c in records})
    notice = (gen.DATA / "OPNsense-LICENSE.txt").read_text(encoding="utf-8")
except (OSError, ValueError, KeyError):
    st.error("The documentation index or licence is unavailable. Check the local installation.")
    st.stop()

st.html(gen.DATA.parent / "style.css")
st.html(f"""
<div class="mast">
  <i class="lens" aria-hidden="true"></i>
  <strong>SupportLens</strong><span>RAG-Powered Technical Support Assistant</span>
</div>
<div class="intro">
  <div class="scope">OPNsense <span>{count} documents &nbsp;·&nbsp; {len(records)} chunks</span></div>
  <h1>What can we help you fix?</h1>
  <p>Get step-by-step guidance with links to the official OPNsense documentation.</p>
</div>""")
with st.container(key="questionbox"):
    with st.container(horizontal=True, key="examples"):
        for label, question in examples.items():
            st.button(label, on_click=select, args=(question,))
    with st.form("support", border=False):
        question = st.text_area("Your question", key="question", height=110,
                                placeholder="What are you trying to fix?", max_chars=700)
        st.caption("Questions and retrieved passages go to Groq. Leave out passwords, private logs and confidential details.")
        submit = st.form_submit_button("Get Answer", type="primary", icon=":material/search:", width="stretch")

if submit:
    st.session_state.pop("result", None)
    if not question.strip():
        st.warning("Enter a question or choose an example.")
    else:
        with st.spinner("Searching the guides and checking citations…"):
            try:
                st.session_state.result = gen.ask(question, resources(), generate)
            except Exception:
                st.error("SupportLens could not complete this request. Check the local model and service configuration.")
if "result" in st.session_state:
    display(st.session_state.result)
with st.expander("How SupportLens works"):
    st.write("MiniLM converts your question into a vector. FAISS finds the three closest passages. Groq drafts steps using those passages. SupportLens checks each source ID and quotation. AI answers can still contain errors.")
with st.expander("Documentation credits and licence"):
    st.markdown("[OPNsense documentation](https://docs.opnsense.org/) · © Copyright 2016–2026, Deciso B.V.")
    st.text(notice)
