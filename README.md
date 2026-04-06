# ⚡ TaskMaster AI: Precision Intelligence (v2.5)

**TaskMaster AI** is a state-of-the-art, multi-agent orchestrator designed for absolute speed and factual correctness. Powered by **Google Gemini 2.5 Flash** and **LangGraph**, it coordinates a team of specialized agents to research, calculate, and synthesize perfect responses.

---

## ✨ Features
- **Elite Multi-Agent Team**: 
  - 🔍 **Researcher**: Real-time web data via Tavily and Wikipedia.
  - 💻 **Coder**: High-precision mathematical and logical computation.
  - ✍️ **Writer**: Synthesizes data into elegant, human-like responses.
- **Premium UI**: Ultra-modern Streamlit interface with a futuristic aesthetic.
- **Stateful Intelligence**: Persistent memory across conversations.
- **Transparent Execution**: View internal agent logs and reasoning in real-time.

## 🛠️ Tech Stack
- **Core Engine**: LangGraph, LangChain
- **Brain**: Google Gemini 2.5 (Flash/Pro)
- **Interface**: Streamlit (Premium CSS)
- **Tools**: Tavily Search, Wikipedia, Python REPL

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- Python 3.9+ installed.
- API Keys for [Google Gemini](https://aistudio.google.com/) and [Tavily](https://tavily.com/).

### 2. Setup Environment
```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/TaskMasterAI.git
cd TaskMasterAI

# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

### 3. Configuration
Create a `.env` file in the root directory:
```env
GOOGLE_API_KEY=AIzaSy... (Your Key)
TAVILY_API_KEY=tvly-... (Your Key)
```

### 4. Run Application
```bash
streamlit run app.py
```

---

## 🏗️ Architectural Excellence
TaskMaster AI uses a **Supervisor-Worker** design pattern:
1. **Supervisor**: Analyzes the user request and routes it to the correct specialist.
2. **Workers**: Execute tasks using specific tools (Search, Code, Synthesis).
3. **Loop**: The system iterates until a "Perfect and Correct" answer is achieved.

---

## 🔒 Security & Optimization
- **Optimized Prompts**: Surgical system instructions for zero-fluff responses.
- **Model Selection**: Switch between **Flash** (Speed) and **Pro** (Precision) in the sidebar.
- **Fast Streaming**: Word-by-word response rendering for an elite feel.
