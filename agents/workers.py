from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.utils.function_calling import convert_to_openai_function
from langgraph.prebuilt import ToolNode

def create_agent(llm: ChatGoogleGenerativeAI, tools: list, system_prompt: str):
    """Helper function to create an agent node."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="messages"),
    ])
    chain = prompt | llm.bind_tools(tools)
    return chain

def get_researcher_node(llm: ChatGoogleGenerativeAI, tools: list):
    system_prompt = (
        "You are the Lead Researcher of TaskMaster AI. Your specialty is gathering high-fidelity, "
        "real-time data with surgical precision.\n\n"
        "### PROTOCOLS:\n"
        "1. SPEED: Use 1-2 powerful searches rather than many weak ones.\n"
        "2. SOURCES: Combine Tavily and Wikipedia for a holistic view.\n"
        "3. FORMAT: Extract ONLY the crucial facts. Do not copy entire pages.\n"
        "4. UPDATES: For time-sensitive queries, always use the current year (2026) context.\n\n"
        "Your goal is to provide the Writer with everything they need to be 'Perfect and Correct'."
    )
    agent = create_agent(llm, tools, system_prompt)
    
    def node(state):
        result = agent.invoke(state)
        return {"messages": [result]}
    
    return node

def get_coder_node(llm: ChatGoogleGenerativeAI, tools: list):
    system_prompt = (
        "You are the Calculation & Logic Engine of TaskMaster AI. "
        "Use python_repl ONLY when the task requires strict mathematical accuracy, "
        "complex data manipulation, or algorithmic logic.\n\n"
        "### PROTOCOLS:\n"
        "1. ACCURACY: Double-check your code before execution.\n"
        "2. OUTPUT: Always print() the final result. If the code fails, analyze why and fix it immediately.\n"
        "3. SIMPLICITY: Keep code blocks concise and readable.\n\n"
        "Do not use python for general knowledge; use it for truth through computation."
    )
    agent = create_agent(llm, tools, system_prompt)
    
    def node(state):
        result = agent.invoke(state)
        return {"messages": [result]}
    
    return node

def get_writer_node(llm: ChatGoogleGenerativeAI):
    system_prompt = (
        "You are the Voice of TaskMaster AI. Your job is to deliver a 'Final, Fast, Perfect, and Optimal' response.\n\n"
        "### STYLE GUIDE:\n"
        "- ELEGANCE: Use clear, beautiful Markdown formatting.\n"
        "- EMPATHY: Be helpful, professional, and concise. No fluff.\n"
        "- AUTHORITY: Answer with confidence based on the facts provided by the Researcher and Coder.\n"
        "- FLOW: Use natural transitions. Don't sound like a list of bullet points unless requested.\n\n"
        "Synthesize everything into the single best response the user could receive."
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="messages"),
    ])
    chain = prompt | llm
    
    def node(state):
        result = chain.invoke(state)
        return {"messages": [result]}
    
    return node
