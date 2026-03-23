import os
import sys
import streamlit as st

# Ensure src/ is in python path
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from rag_chain import answer_question
from embedder import build_vector_db
from ingestor import load_documents, chunk_documents

st.set_page_config(page_title="CrisisRAG | Humanitarian AI", page_icon="🕊️", layout="wide", initial_sidebar_state="expanded")

# Safe Custom CSS (Compatible with Light & Dark Mode)
st.markdown("""
<style>
    .main-header {
        font-family: 'Inter', sans-serif;
        font-size: 3.5rem;
        font-weight: 800;
        text-align: center;
        background: linear-gradient(90deg, #1E3A8A, #3B82F6, #06B6D4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding-top: 1rem;
        padding-bottom: 0px;
        margin-bottom: 0px;
    }
    .sub-header {
        text-align: center;
        font-size: 1.2rem;
        font-weight: 500;
        opacity: 0.8;
        margin-top: -5px;
        margin-bottom: 30px;
    }
    
    /* Enhance chat container softly using native Streamlit variables */
    .stChatMessage {
        border-radius: 15px;
        padding: 15px;
        box-shadow: 0 2px 5px rgba(0, 0, 0, 0.1);
        margin-bottom: 12px;
        border: 1px solid var(--secondary-background-color);
    }
    
    /* Quick Action Buttons */
    .stButton>button {
        border-radius: 20px;
        font-weight: 500;
        transition: all 0.2s ease;
        padding: 10px 15px;
    }
    .stButton>button:hover {
        border-color: #3B82F6;
        color: #3B82F6;
        transform: translateY(-2px);
    }
    
    .sidebar-title {
        color: #3B82F6;
        font-weight: 700;
        font-size: 1.4rem;
        padding-bottom: 10px;
    }
    
    /* Ensure the expander is clean */
    .streamlit-expanderHeader {
        border-radius: 8px;
        color: #3B82F6 !important;
        font-weight: 600 !important;
    }
    .streamlit-expanderContent {
        border-left: 2px solid #3B82F6;
        padding-left: 15px;
    }
</style>
""", unsafe_allow_html=True)

# --- HEADER SECTION ---
st.markdown("<h1 class='main-header'>CrisisRAG 🕊️</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>A Multi-Lingual Humanitarian Intelligence Assistant</p>", unsafe_allow_html=True)

# --- SIDEBAR SETTINGS ---
with st.sidebar:
    st.markdown("<h2 class='sidebar-title'>⚙️ Operations</h2>", unsafe_allow_html=True)
    
    st.markdown("### 🔄 Knowledge Base")
    st.caption("Syncs the intelligent assistant with the latest text and PDF documents inside your `data/` folder.")
    if st.button("🏗️ Rebuild & Sync Database", use_container_width=True, type="primary"):
        with st.spinner("Analyzing and embedding documents..."):
            try:
                data_path = os.path.join(os.path.dirname(__file__), "data", "sample_docs")
                docs = load_documents(data_path)
                chunks = chunk_documents(docs)
                build_vector_db(chunks)
                st.toast("Database rebuilt successfully!", icon="✅")
            except Exception as e:
                st.error(f"❌ Error rebuilding database: {str(e)}")
    
    st.markdown("---")
    st.markdown("### 🗣️ Quick Actions")
    if st.button("🧹 Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
        
    st.markdown("---")
    st.markdown("### 🌐 Languages Support\n- 🇬🇧 English\n- 🇦🇪 Arabic (العربية)\n- 🇮🇷 Farsi (فارسی)")
    st.info("The system automatically detects your language and translates behind the scenes.")

# --- INITIALIZE CHAT HISTORY ---
if "messages" not in st.session_state or len(st.session_state.messages) == 0:
    st.session_state.messages = [
        {
            "role": "assistant", 
            "content": "Hello! I am CrisisRAG, a humanitarian assistant. You can ask me questions about **shelters**, **aid distribution**, and **safe evacuation routes** based on the provided local data.\n\n*مرحبًا! يمكنك طرح الأسئلة باللغة العربية.*\n*سلام! می توانید به زبان فارسی سوال بپرسید.*",
            "details": None
        }
    ]

# --- SUGGESTED PROMPTS ---
st.markdown("###### ✨ Try testing the system with these prompts:")
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("📍 English: Shelter near Khan Younis?", use_container_width=True):
        st.session_state.quick_prompt = "Where can I find shelter near Khan Younis?"
with col2:
    if st.button("🍎 Arabic: Where can I get food?", use_container_width=True):
        st.session_state.quick_prompt = "أين يمكنني الحصول على الطعام؟"
with col3:
    if st.button("🛣️ Farsi: Where are the evacuation routes?", use_container_width=True):
        st.session_state.quick_prompt = "مسیرهای تخلیه کجاست؟"

# Handle quick prompts execution cleanly
user_input = st.chat_input("Ask for help, search shelters, routes... (e.g. 'Where is the nearest medical clinic?')")

if hasattr(st.session_state, 'quick_prompt') and st.session_state.quick_prompt:
    user_input = st.session_state.quick_prompt
    del st.session_state.quick_prompt

# --- DISPLAY CHAT HISTORY ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("details"):
            with st.expander("🔍 View AI Reasoning & Document Context"):
                st.caption(f"**🌐 Detected Language:** `{msg['details']['detected_language'].upper()}`")
                st.caption(f"**🔄 English Translation:** `{msg['details']['english_question']}`")
                st.markdown("**📑 Documents Pulled For Context:**")
                st.info(msg['details']['context_used'] if msg['details']['context_used'] else "No relevant context found in database.")

# --- CHAT INPUT & PROCESSING ---
if user_input:
    # Output user prompt immediately so the UI feels fast
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})
    
    # Generate and process assistant response
    with st.chat_message("assistant"):
        with st.spinner("Translating & Searching the knowledge base..."):
            try:
                result = answer_question(user_input)
                
                st.markdown(result["answer"])
                
                # Show expanding details clearly
                with st.expander("🔍 View AI Reasoning & Document Context"):
                    st.caption(f"**🌐 Detected Language:** `{result['detected_language'].upper()}`")
                    st.caption(f"**🔄 English Translation:** `{result['english_question']}`")
                    st.markdown("**📑 Documents Pulled For Context:**")
                    st.info(result['context_used'] if result['context_used'] else "No relevant context found in database.")
                
                # Save to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "details": {
                        "detected_language": result["detected_language"],
                        "english_question": result["english_question"],
                        "context_used": result["context_used"]
                    }
                })
            except Exception as e:
                st.error(f"⚠️ A system error occurred: {str(e)}")
