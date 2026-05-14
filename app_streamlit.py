import streamlit as st
import requests
import time

# --- CONFIGURATION ---
BACKEND_URL = "http://localhost:8000"
USER_ID = 100034

st.set_page_config(
    page_title="Legal Assistant | Professional RAG",
    page_icon="⚖️",
    layout="wide",
)

# --- CUSTOM CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&family=Outfit:wght@400;700&display=swap');

    :root {
        --primary: #1e293b; /* Slate 800 */
        --bg-light: #ffffff;
        --card-bg: #f8fafc; /* Slate 50 */
        --accent: #e2e8f0; /* Slate 200 */
        --border: #cbd5e1; /* Slate 300 */
    }

    .main {
        background-color: var(--bg-light);
        font-family: 'Inter', sans-serif;
    }

    [data-testid="stAppViewContainer"] {
        background-color: var(--bg-light);
    }

    h1, h2, h3 {
        font-family: 'Outfit', sans-serif !important;
        color: var(--primary) !important;
    }

    .stButton>button {
        border-radius: 8px;
        background: var(--primary);
        color: #ffffff;
        border: none;
        padding: 0.5rem 1.2rem;
        transition: all 0.2s ease;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    .stButton>button:hover {
        background: #334155; /* Slate 700 */
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
    }

    .chat-card {
        background: var(--card-bg);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        border: 1px solid var(--border);
    }

    /* Professional Sidebar */
    [data-testid="stSidebar"] {
        background-color: #f1f5f9; /* Slate 100 */
        border-right: 1px solid var(--border);
    }
    
    /* Adjust text colors for light theme */
    .stMarkdown, p, span {
        color: #334155 !important;
    }
</style>
""", unsafe_allow_html=True)

# --- STATE INITIALIZATION ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://img.icons8.com/parakeet/96/scales.png", width=60)
    st.title("System")
    
    st.markdown("---")
    st.subheader("📁 Documents")
    
    uploaded_file = st.file_uploader("Upload Legal Document", type=["pdf", "png", "jpg", "jpeg", "tiff", "bmp", "gif"], label_visibility="collapsed")
    if uploaded_file:
        if st.button("Index Document", use_container_width=True):
            files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
            data = {"user_id": str(USER_ID), "public": "False"}
            with st.spinner("Analyzing..."):
                try:
                    resp = requests.post(f"{BACKEND_URL}/upload", files=files, data=data)
                    if resp.status_code == 200 and resp.json().get("success"):
                        st.success(f"Indexed {resp.json().get('chunks')} chunks.")
                    else:
                        st.error("Upload failed.")
                except Exception as e:
                    st.error(f"Network error: {e}")

    st.markdown("---")
    st.subheader("System Status")
    try:
        health = requests.get(f"{BACKEND_URL}/", timeout=2)
        if health.status_code == 200:
            st.markdown('<p style="color:#059669; font-size: 0.9rem;">● Online</p>', unsafe_allow_html=True)
        else:
            st.markdown('<p style="color:#dc2626; font-size: 0.9rem;">● Offline</p>', unsafe_allow_html=True)
    except:
        st.markdown('<p style="color:#dc2626; font-size: 0.9rem;">● Connection Error</p>', unsafe_allow_html=True)

# --- MAIN CHAT INTERFACE ---
st.title("Legal Assistant")
st.markdown("##### *Strategic Legal Retrieval System*")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("chunks"):
            with st.expander("Evidence Sources"):
                for idx, chunk in enumerate(message["chunks"]):
                    st.markdown(f"**[{idx+1}]** {chunk['metadata']['document_name']}")
                    st.caption(chunk['chunk_text'])

# Chat input
if prompt := st.chat_input("Enter your query..."):
    # Add user message to state
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        with st.spinner("Retrieving facts..."):
            try:
                payload = {"query": prompt, "user_id": USER_ID}
                resp = requests.post(f"{BACKEND_URL}/answer", json=payload)
                
                if resp.status_code == 200:
                    data = resp.json()
                    answer = data.get("answer", "I couldn't find a definitive reference.")
                    chunks = data.get("chunks", [])
                    
                    # Professional Simulated Streaming (preserves formatting)
                    lines = answer.splitlines()
                    for line_idx, line in enumerate(lines):
                        words = line.split()
                        for word_idx, word in enumerate(words):
                            full_response += word + " "
                            message_placeholder.markdown(full_response + "▌")
                            time.sleep(0.005)
                        if line_idx < len(lines) - 1:
                            full_response += "\n"
                    message_placeholder.markdown(full_response)
                    
                    if chunks:
                        with st.expander("Evidence Sources"):
                            for idx, c in enumerate(chunks):
                                st.markdown(f"**[{idx+1}]** {c['metadata']['document_name']}")
                                st.caption(c['chunk_text'])
                    
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": answer,
                        "chunks": chunks
                    })
                else:
                    st.error("Intelligence service unavailable.")
            except Exception as e:
                st.error(f"System Error: {e}")

# Padding
st.markdown("<br><br>", unsafe_allow_html=True)
