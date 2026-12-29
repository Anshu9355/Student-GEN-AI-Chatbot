
import streamlit as st

from rag_service import initialize_rag, ask_question


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="StudentGPT | AI Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f5f7fb;
    color: #172033;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1050px;
    padding-top: 2rem;
    padding-bottom: 7rem;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #263247;
}

[data-testid="stSidebar"] * {
    color: #e5e7eb;
}

[data-testid="stSidebar"] .stButton button {
    background: #263449;
    color: white;
    border: 1px solid #37465c;
    border-radius: 10px;
    padding: 11px;
}

[data-testid="stSidebar"] .stButton button:hover {
    background: #34465f;
    border-color: #7186a5;
}

/* Branding */

.brand {
    padding: 18px 5px 25px 5px;
}

.brand-icon {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    width: 48px;
    height: 48px;
    border-radius: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 25px;
    margin-bottom: 15px;
}

.brand-name {
    font-size: 25px;
    font-weight: 800;
    color: white;
    letter-spacing: -1px;
}

.brand-sub {
    color: #9ca3af;
    font-size: 12px;
    margin-top: 5px;
}

/* Main heading */

.top-label {
    color: #6366f1;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.main-heading {
    font-size: 36px;
    font-weight: 800;
    color: #172033;
    letter-spacing: -1.5px;
    margin-top: 8px;
}

.subtitle {
    color: #64748b;
    font-size: 15px;
    margin-top: 5px;
}

/* Welcome card */

.welcome-card {
    background: linear-gradient(120deg, #eef2ff, #f5f3ff);
    border: 1px solid #e0e7ff;
    padding: 28px;
    border-radius: 18px;
    margin-top: 25px;
    margin-bottom: 25px;
}

.welcome-title {
    font-size: 22px;
    font-weight: 700;
    color: #312e81;
}

.welcome-text {
    color: #5b5b82;
    font-size: 14px;
    margin-top: 8px;
    line-height: 1.7;
}

/* Suggestion cards */

.suggestion {
    background: white;
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    padding: 17px;
    min-height: 95px;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.03);
}

.suggestion-title {
    color: #263449;
    font-weight: 700;
    font-size: 14px;
}

.suggestion-text {
    color: #64748b;
    font-size: 12px;
    margin-top: 6px;
}

/* Chat */

[data-testid="stChatMessage"] {
    background: white;
    border: 1px solid #e9edf5;
    border-radius: 17px;
    padding: 18px;
    margin-bottom: 15px;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.025);
}

[data-testid="stChatMessage"] p {
    color: #263449;
    line-height: 1.8;
    font-size: 14px;
}

/* Chat input */

[data-testid="stChatInput"] {
    border: 1px solid #dce2ee;
    border-radius: 16px;
    background: white;
    box-shadow: 0 5px 25px rgba(15, 23, 42, 0.07);
}

[data-testid="stChatInput"] textarea {
    color: #172033 !important;
    font-size: 14px !important;
}

/* Buttons */

.stButton button {
    border-radius: 11px;
    font-weight: 600;
}

/* Sources */

[data-testid="stExpander"] {
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    background: #ffffff;
}

/* Divider */

hr {
    border-color: #e5e7eb;
}

.footer {
    text-align: center;
    color: #94a3b8;
    font-size: 11px;
    padding: 25px 0;
}

</style>
""", unsafe_allow_html=True)


# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None


# ---------------- LOAD RAG ----------------

@st.cache_resource
def load_rag_system():
    return initialize_rag()


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("""
    <div class="brand">
        <div class="brand-icon">🎓</div>
        <div class="brand-name">StudentGPT</div>
        <div class="brand-sub">YOUR PERSONAL POLICY ASSISTANT</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### 💬 Workspace")

    if st.button("＋  New Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("### ⚙️ About StudentGPT")

    st.caption(
        "An intelligent assistant that answers "
        "student queries using institutional documents."
    )

    st.divider()

    st.markdown("### ✨ Capabilities")

    st.markdown("""
    - 📚 Policy-based answers
    - 🔍 Semantic document search
    - 🤖 Google Gemini AI
    - 📄 Source references
    - 🌐 Hindi & English support
    """)

    st.divider()

    st.markdown("### 🛠️ Technology")

    st.caption("LLM · Google Gemini")
    st.caption("Vector DB · ChromaDB")
    st.caption("Framework · LangChain")

    st.divider()

    st.caption("StudentGPT v1.0")


# ---------------- MAIN HEADER ----------------

st.markdown(
    '<div class="top-label">AI POWERED STUDENT SUPPORT</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-heading">Student Policy Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Your questions. Your documents. Clear answers.</div>',
    unsafe_allow_html=True
)

st.divider()


# ---------------- INITIALIZE RAG ----------------

if st.session_state.rag_chain is None:

    with st.spinner("Connecting to StudentGPT..."):

        try:
            st.session_state.rag_chain = load_rag_system()

        except Exception as e:
            st.error(f"Unable to initialize AI Assistant: {e}")
            st.stop()


# ---------------- WELCOME SCREEN ----------------

if not st.session_state.messages:

    st.markdown("""
    <div class="welcome-card">
        <div class="welcome-title">👋 Welcome to StudentGPT!</div>
        <div class="welcome-text">
            I'm your AI-powered student policy assistant.
            Ask me anything about your institutional policies,
            rules and guidelines. I'll find relevant information
            directly from your documents.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### 💡 Try asking something")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="suggestion">
            <div class="suggestion-title">📋 Attendance Policy</div>
            <div class="suggestion-text">
                What are the attendance requirements?
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="suggestion">
            <div class="suggestion-title">📝 Examination Rules</div>
            <div class="suggestion-text">
                Explain the examination rules.
            </div>
        </div>
        """, unsafe_allow_html=True)

    col3, col4 = st.columns(2)

    with col3:
        st.markdown("""
        <div class="suggestion">
            <div class="suggestion-title">🎓 Student Guidelines</div>
            <div class="suggestion-text">
                What guidelines should students follow?
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div class="suggestion">
            <div class="suggestion-title">📚 Policy Information</div>
            <div class="suggestion-text">
                Summarize the student policy.
            </div>
        </div>
        """, unsafe_allow_html=True)


# ---------------- DISPLAY CHAT HISTORY ----------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("📚 View document sources"):

                    for source in sources:

                        st.markdown(
                            f"**📄 {source['source']}**"
                        )

                        st.write(source["content"])
                        st.divider()


# ---------------- CHAT INPUT ----------------

question = st.chat_input(
    "Ask anything about student policies..."
)


# ---------------- PROCESS QUESTION ----------------

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("StudentGPT is preparing your answer..."):

            try:

                result = ask_question(
                    st.session_state.rag_chain,
                    question
                )

                answer = result["answer"]
                sources = result["sources"]

                st.markdown(answer)

                if sources:

                    with st.expander("📚 View document sources"):

                        for source in sources:

                            st.markdown(
                                f"**📄 {source['source']}**"
                            )

                            st.write(source["content"])
                            st.divider()

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:

                st.error(f"Something went wrong: {e}")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "Sorry, I couldn't process your question. Please try again."
                })


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    StudentGPT · AI Student Policy Assistant · Powered by Google Gemini
</div>
""", unsafe_allow_html=True)
