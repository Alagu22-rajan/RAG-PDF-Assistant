import streamlit as st
import requests
import os

from pathlib import Path
from dotenv import load_dotenv


# Load environment variables
BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

BACKEND_URL = os.getenv(
    "BACKEND_URL",
    "http://localhost:8000"
)


# Configure Streamlit page
st.set_page_config(
    page_title="RAG PDF Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Initialize session state
if "document_id" not in st.session_state:
    st.session_state.document_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_info" not in st.session_state:
    st.session_state.document_info = None


# Display source references
def display_sources(sources):

    if sources:

        with st.expander("📖 Source References"):

            for source in sources:

                st.write(
                    f"📄 {source['filename']} "
                    f"— Page {source['page']}"
                )


# Check backend connection
def check_backend():

    try:

        response = requests.get(
            f"{BACKEND_URL}/health",
            timeout=5
        )

        return response.status_code == 200

    except requests.RequestException:

        return False


# Sidebar
with st.sidebar:

    st.title("📚 PDF Assistant")

    st.caption("Your AI-powered document assistant")

    st.divider()

    # Backend connection status
    backend_online = check_backend()

    if backend_online:
        st.success("🟢 Backend Connected")
    else:
        st.error("🔴 Backend Disconnected")

    st.divider()

    # PDF upload section
    st.subheader("📂 Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    st.caption("Maximum file size: 10 MB")

    # Process PDF
    if st.button(
        "🚀 Process PDF",
        type="primary",
        use_container_width=True,
        disabled=not backend_online
    ):

        if uploaded_file is None:

            st.warning("Please select a PDF file.")

        elif uploaded_file.size > 10 * 1024 * 1024:

            st.error("PDF size must be within 10 MB.")

        else:

            try:

                with st.spinner("Processing PDF..."):

                    files = {
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf"
                        )
                    }

                    response = requests.post(
                        f"{BACKEND_URL}/upload",
                        files=files,
                        timeout=180
                    )

                    if response.status_code == 200:

                        result = response.json()

                        st.session_state.document_id = (
                            result["document_id"]
                        )

                        st.session_state.document_info = result

                        st.session_state.messages = []

                        st.success("PDF processed successfully!")

                    else:

                        st.error(
                            response.json().get(
                                "detail",
                                "PDF processing failed."
                            )
                        )

            except requests.RequestException:

                st.error(
                    "Unable to process PDF. Check the backend."
                )

    # Display document information
    if st.session_state.document_info:

        info = st.session_state.document_info

        st.divider()

        st.subheader("📊 Active Document")

        st.write(info["filename"])

        col1, col2 = st.columns(2)

        col1.metric("Pages", info["total_pages"])

        col2.metric("Chunks", info["total_chunks"])

        col3, col4 = st.columns(2)

        col3.metric("Vectors", info["total_vectors"])

        col4.metric("Dimensions", info["vector_dimension"])

        st.caption(
            f"Embedding Model: {info['embedding_model']}"
        )

        st.caption("Vector Store: FAISS")

    st.divider()

    # Clear conversation
    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


# Main application header
st.title("💬 Chat with your PDF")

st.markdown(
    "Upload a document, ask questions and discover "
    "answers with source references."
)

st.divider()


# Welcome screen
if not st.session_state.document_id:

    st.info(
        "👈 Upload a PDF and click Process PDF to get started."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        with st.container(border=True):

            st.subheader("📄 Upload")

            st.write(
                "Select your PDF document from the sidebar."
            )

    with col2:

        with st.container(border=True):

            st.subheader("🧠 Process")

            st.write(
                "AI extracts text and generates embeddings."
            )

    with col3:

        with st.container(border=True):

            st.subheader("💬 Ask")

            st.write(
                "Ask questions and receive answers with sources."
            )


# Display existing conversation
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            display_sources(
                message.get("sources", [])
            )


# Chat input
question = st.chat_input(
    "Ask anything about your PDF...",
    disabled=(
        not st.session_state.document_id
        or not backend_online
    )
)


# Process user question
if question and question.strip():

    # Display user message
    with st.chat_message("user"):

        st.markdown(question)

    # Save user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    # Display assistant response
    with st.chat_message("assistant"):

        try:

            with st.spinner("Searching your document..."):

                payload = {
                    "document_id": st.session_state.document_id,
                    "question": question
                }

                response = requests.post(
                    f"{BACKEND_URL}/ask",
                    json=payload,
                    timeout=120
                )

                if response.status_code == 200:

                    result = response.json()

                    answer = result["answer"]

                    sources = result["sources"]

                    st.markdown(answer)

                    display_sources(sources)

                    # Save assistant response
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                else:

                    st.error(
                        response.json().get(
                            "detail",
                            "Unable to generate answer."
                        )
                    )

        except requests.RequestException:

            st.error(
                "Unable to connect to the backend."
            )