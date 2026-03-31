# 🚀 TaskMaster AI: Rapid Intelligence

TaskMaster AI is a high-speed, multi-agent researcher built with LangGraph and Streamlit. It leverages Google Gemini 2.5 Flash for rapid analysis and integrates Tavily Search and Wikipedia for real-time information retrieval.

## ✨ Features
- **Multi-Agent Workflow**: Powered by LangGraph for structured reasoning.
- **Real-Time Search**: Integrated Tavily Search for the latest web data.
- **Knowledge Base**: Wikipedia integration for factual summaries.
- **Stateful Memory**: Remembers conversation context across the session.
- **Human-in-the-Loop**: Built-in approval mechanisms for critical tasks.

## 🛠️ Tech Stack
- **LLM**: Google Gemini 2.5 Flash
- **Framework**: LangGraph, LangChain
- **UI**: Streamlit
- **Tools**: Tavily Search, Wikipedia API

---

## 📥 Local Setup

1. **Clone the Repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/TaskMasterAI.git
   cd TaskMasterAI
   ```

2. **Create a Virtual Environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables**
   Create a `.env` file in the root directory:
   ```env
   GOOGLE_API_KEY=your_gemini_api_key_here
   TAVILY_API_KEY=your_tavily_api_key_here
   ```

5. **Run the Application**
   ```bash
   streamlit run app.py
   ```

---

## ☁️ Deployment (Streamlit Cloud)

1. **Push to GitHub**: Upload your code to a public or private repository.
2. **Connect to Streamlit Cloud**:
   - Go to [share.streamlit.io](https://share.streamlit.io/).
   - Connect your GitHub repo.
3. **Configure Secrets**:
   In the Streamlit Cloud dashboard, go to **Settings > Secrets** and paste your keys:
   ```toml
   GOOGLE_API_KEY = "your_gemini_api_key_here"
   TAVILY_API_KEY = "your_tavily_api_key_here"
   ```
4. **Deploy**: Click "Deploy" and your app will be live!

---

## 🔒 Security
- **Never commit your `.env` file** to GitHub. It is already added to `.gitignore`.
- Use **Streamlit Secrets** or **Environment Variables** for production keys.
