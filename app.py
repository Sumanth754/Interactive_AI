import streamlit as st
import os
import time
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
from graph.builder import create_workflow

from dotenv import load_dotenv

# Load .env file for local development
load_dotenv()

# --- 1. BACKEND KEYS ---
def get_secret(key_name):
    # Try Streamlit Secrets (Cloud)
    try:
        if key_name in st.secrets:
            return st.secrets[key_name]
    except Exception:
        pass
    # Try Environment Variables (.env / Local)
    return os.getenv(key_name)

GOOGLE_API_KEY = get_secret("GOOGLE_API_KEY")
TAVILY_API_KEY = get_secret("TAVILY_API_KEY")

if not GOOGLE_API_KEY or not TAVILY_API_KEY:
    st.error("🔑 API Keys not found! Please set GOOGLE_API_KEY and TAVILY_API_KEY in .env or Streamlit Secrets.")
    st.stop()

os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY
os.environ["TAVILY_API_KEY"] = TAVILY_API_KEY

# Page Config
st.set_page_config(page_title="TaskMaster AI", page_icon="🤖", layout="wide")

# Sidebar
with st.sidebar:
    st.title("⚙️ TaskMaster Settings")
    
    # Toggle for API Keys
    if "show_api_keys" not in st.session_state:
        st.session_state.show_api_keys = False
    
    if st.button("🔑 Toggle API Configuration"):
        st.session_state.show_api_keys = not st.session_state.show_api_keys
    
    if st.session_state.show_api_keys:
        with st.expander("API & Model Configuration", expanded=True):
            st.success("✅ Backend Keys Active")
            st.info("Using: **gemini-1.5-flash**")

    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.session_state.graph = None
        # Starting a new thread_id resets the memory
        st.session_state.thread_id = str(time.time())
        st.rerun()

    st.markdown("---")
    st.markdown("### 🔍 Capabilities & Tips")
    st.info("I remember your conversation and find direct job links.")
    with st.expander("💡 Pro Tips"):
        st.write("- **Rate Limits:** If you see a '429' error, wait 30 seconds and try again.")
        st.write("- **Job Links:** Ask for 'Direct Application Links' specifically.")
        st.write("- **Memory:** I know what we discussed earlier in this session.")
    with st.expander("⚠️ Known Limitations"):
        st.write("- Cannot fill out job applications for you.")
        st.write("- Cannot bypass paywalls or private company data.")
        st.write("- Cannot find contact details for specific hiring managers.")

def init_graph():
    # Locked to models/gemini-2.5-flash as verified for this API key
    try:
        llm = ChatGoogleGenerativeAI(
            model="models/gemini-2.5-flash", 
            api_key=GOOGLE_API_KEY,
            temperature=0,
            max_retries=10,
        )
        return create_workflow(llm)
    except Exception as e:
        st.error(f"Startup Error: {str(e)}")
        return None

# Main UI
st.title("🚀 TaskMaster AI: Rapid Intelligence")
st.markdown("*High-Speed Multi-Agent Researcher*")

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "graph" not in st.session_state:
    st.session_state.graph = None
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "rapid_chat_v1"
if "interrupt_state" not in st.session_state:
    st.session_state.interrupt_state = None

# Chat Interface
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.write(msg.content)
    elif isinstance(msg, AIMessage):
        if msg.content:
            with st.chat_message("assistant"):
                content = msg.content
                # Handle list of dictionaries (Gemini format)
                if isinstance(content, list):
                    text_parts = []
                    for part in content:
                        if isinstance(part, dict) and "text" in part:
                            text_parts.append(part["text"])
                        elif isinstance(part, str):
                            text_parts.append(part)
                    content = "".join(text_parts)
                st.markdown(content)

# Input
user_input = st.chat_input("Enter your request for rapid analysis...")

if user_input:
    st.session_state.messages.append(HumanMessage(content=user_input))
    with st.chat_message("user"):
        st.write(user_input)
    
    if st.session_state.graph is None:
        st.session_state.graph = init_graph()
    
    if st.session_state.graph:
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        
        with st.status("⚡ Processing...", expanded=True) as status:
            try:
                events = st.session_state.graph.stream(
                    {"messages": [HumanMessage(content=user_input)]},
                    config,
                    stream_mode="values"
                )
                
                for event in events:
                    if "messages" in event:
                        msg = event["messages"][-1]
                        if isinstance(msg, AIMessage):
                            if msg.tool_calls:
                                st.write(f"🔍 Searching: `{msg.tool_calls[0]['name']}`")
                                time.sleep(0.5) # Reduced delay for faster performance
                            elif msg.content:
                                if len(msg.content) > 10:
                                    st.write(f"📝 {msg.content[:100]}...")
                
                # Get final state to check for interrupts or completion
                final_state = st.session_state.graph.get_state(config)
                
                if final_state.next:
                    st.session_state.interrupt_state = final_state
                    status.update(label="✋ Approval Required", state="complete")
                else:
                    status.update(label="✅ Task Finished", state="complete")
                    # Store final message in history for memory display
                    msgs = final_state.values.get("messages", [])
                    for m in reversed(msgs):
                        if isinstance(m, AIMessage) and not m.tool_calls:
                            st.session_state.messages.append(m)
                            st.rerun()
                            break
            except Exception as e:
                if "429" in str(e):
                    st.warning("⚠️ Speed Limit Hit. Pausing 10s...")
                    time.sleep(10)
                    st.info("Please resubmit your last request.")
                else:
                    st.error(f"Error: {str(e)}")
                status.update(label="❌ Stopped", state="error")

# Approval UI
if st.session_state.interrupt_state:
    state = st.session_state.interrupt_state
    if state.next and "human_approval" in state.next:
        with st.expander("✋ **Action Approval Required**", expanded=True):
            st.warning("The agent is ready for the next critical step.")
            col1, col2 = st.columns(2)
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            with col1:
                if st.button("✅ Approve", use_container_width=True):
                    st.session_state.graph.update_state(config=config, values={"approved": True}, as_node="human_approval")
                    st.session_state.interrupt_state = None
                    st.rerun()
            with col2:
                if st.button("❌ Deny", use_container_width=True):
                    st.session_state.graph.update_state(config=config, values={"approved": False}, as_node="human_approval")
                    st.session_state.interrupt_state = None
                    st.rerun()
