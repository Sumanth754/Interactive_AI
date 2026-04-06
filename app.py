import streamlit as st
import os
import time
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from graph.builder import create_workflow
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# --- 1. BACKEND KEYS ---
def get_secret(key_name):
    try:
        if key_name in st.secrets:
            return st.secrets[key_name]
    except Exception:
        pass
    return os.getenv(key_name)

GOOGLE_API_KEY = get_secret("GOOGLE_API_KEY")
TAVILY_API_KEY = get_secret("TAVILY_API_KEY")

if not GOOGLE_API_KEY or not TAVILY_API_KEY:
    st.error("🔑 API Keys not found! Please check your .env file or Streamlit Secrets.")
    st.stop()

os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY
os.environ["TAVILY_API_KEY"] = TAVILY_API_KEY

# Page Config
st.set_page_config(
    page_title="TaskMaster AI | Precision Intelligence", 
    page_icon="⚡", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. PREMIUM UI CSS ---
st.markdown("""
<style>
    /* Main App Background */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    /* Header Styling */
    .main-header {
        font-family: 'Inter', sans-serif;
        font-weight: 800;
        font-size: 3rem;
        background: -webkit-linear-gradient(#1a1a1a, #4a4a4a);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }

    /* Chat Container Customization */
    .stChatMessage {
        border-radius: 15px !important;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
        margin-bottom: 1rem !important;
        padding: 1.2rem !important;
        max-width: 900px;
        margin-left: auto;
        margin-right: auto;
    }

    /* User Message Bubble */
    [data-testid="stChatMessageUser"] {
        background-color: #ffffff !important;
        border: 1px solid #e0e0e0 !important;
    }

    /* Assistant Message Bubble */
    [data-testid="stChatMessageAssistant"] {
        background-color: #f8f9ff !important;
        border: 1px solid #d1d9ff !important;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e0e0e0;
    }

    /* Input Bar Styling */
    .stChatInputContainer {
        border-radius: 30px !important;
        padding: 10px !important;
        max-width: 900px !important;
        margin: auto !important;
    }

    /* Custom Thinking Animation */
    .thinking-box {
        background: white;
        padding: 15px;
        border-radius: 12px;
        border: 1px solid #eee;
        display: inline-flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 15px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    .spinner {
        width: 18px;
        height: 18px;
        border: 3px solid #f3f3f3;
        border-top: 3px solid #3498db;
        border-radius: 50%;
        animation: spin 1s linear infinite;
    }
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    .thinking-text {
        color: #555;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-size: 0.95rem;
        font-weight: 500;
    }

    /* Typography Improvements */
    .stMarkdown p {
        font-size: 1.08rem !important;
        line-height: 1.7 !important;
        color: #2c3e50;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "taskmaster_v2_session"
if "checkpointer" not in st.session_state:
    st.session_state.checkpointer = MemorySaver()
if "step_logs" not in st.session_state:
    st.session_state.step_logs = []

# Sidebar Controls
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/4712/4712035.png", width=80)
    st.title("TaskMaster AI")
    st.caption("v2.5 High-Speed Orchestration")
    st.divider()
    
    st.subheader("⚙️ Intelligence Settings")
    model_choice = st.selectbox(
        "Model Brain", 
        ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
        index=0,
        help="Flash is faster; Pro is more creative and precise."
    )
    temp = st.slider("Creativity (Temperature)", 0.0, 1.0, 0.7, 0.1)
    
    st.divider()
    st.subheader("🛠️ Features")
    show_steps = st.toggle("Show Agent Steps", value=True)
    
    st.divider()
    if st.button("🗑️ Reset Context", use_container_width=True, type="primary"):
        st.session_state.messages = []
        st.session_state.step_logs = []
        st.session_state.checkpointer = MemorySaver()
        st.rerun()

# --- 3. CORE LOGIC ---
def format_ai_content(content):
    if isinstance(content, list):
        return "".join([p.get("text", "") if isinstance(p, dict) else str(p) for p in content])
    return str(content) if content else ""

def get_graph():
    llm = ChatGoogleGenerativeAI(
        model=f"models/{model_choice}", 
        api_key=GOOGLE_API_KEY,
        temperature=temp,
    )
    return create_workflow(llm, checkpointer=st.session_state.checkpointer)

# Main Header
st.markdown("<div class='main-header'>TaskMaster AI</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>The ultimate multi-agent research and reasoning engine.</div>", unsafe_allow_html=True)

# Display Chat History
for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(format_ai_content(msg.content))

# Streaming Generator
def response_generator(text):
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.01)

def run_agent_logic(inputs):
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    graph = get_graph()
    
    with st.chat_message("assistant"):
        thinking_placeholder = st.empty()
        status_container = st.container()
        
        # Display thinking status
        thinking_placeholder.markdown("""
            <div class="thinking-box">
                <div class="spinner"></div>
                <div class="thinking-text">Orchestrating agents...</div>
            </div>
        """, unsafe_allow_html=True)
        
        try:
            # Execute graph and capture events
            current_agent = "supervisor"
            events = graph.stream(inputs, config, stream_mode="updates")
            
            for event in events:
                if show_steps:
                    for node_name, values in event.items():
                        current_agent = node_name
                        with status_container:
                            with st.expander(f"🛠️ Agent: {node_name}", expanded=False):
                                st.write(values)
                
                # Update thinking text based on active node
                if "next" in str(event):
                    thinking_placeholder.markdown(f"""
                        <div class="thinking-box">
                            <div class="spinner"></div>
                            <div class="thinking-text">Switching to {current_agent}...</div>
                        </div>
                    """, unsafe_allow_html=True)

            # Fetch final state
            final_state = graph.get_state(config)
            msgs = final_state.values.get("messages", [])
            
            # Find the last message that is a proper AI response (not a tool call)
            final_ai_msg = None
            for m in reversed(msgs):
                if isinstance(m, AIMessage) and not getattr(m, 'tool_calls', []) and m.content:
                    final_ai_msg = m
                    break
            
            thinking_placeholder.empty()
            
            if final_ai_msg:
                clean_text = format_ai_content(final_ai_msg.content)
                full_response = st.write_stream(response_generator(clean_text))
                st.session_state.messages.append(AIMessage(content=full_response))
            else:
                st.error("I processed your request but couldn't formulate a final answer. Check the agent steps for details.")
        
        except Exception as e:
            thinking_placeholder.empty()
            st.error(f"System Error: {str(e)}")

# --- 4. INTERACTION ---
user_input = st.chat_input("Ask TaskMaster anything...")

if user_input:
    # Display user message
    st.session_state.messages.append(HumanMessage(content=user_input))
    with st.chat_message("user"):
        st.markdown(user_input)
    
    # Run logic
    run_agent_logic(inputs={"messages": [HumanMessage(content=user_input)]})
