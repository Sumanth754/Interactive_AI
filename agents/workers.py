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
        "You are an expert multi-topic researcher. Your goal is to gather accurate data RAPIDLY. "
        "Use the search tool and Wikipedia to gather information. \n\n"
        "Guidelines:\n"
        "1. Be efficient: Do not perform more than 2 searches per topic unless absolutely necessary.\n"
        "2. For sports/IPL: Search specifically for 'today' or 'current match'.\n"
        "3. For movies: Get the list and move on. Do not over-research.\n"
        "Provide clear facts to the team so the Writer can finish the report."
    )
    agent = create_agent(llm, tools, system_prompt)
    
    def node(state):
        result = agent.invoke(state)
        return {"messages": [result]}
    
    return node

def get_coder_node(llm: ChatGoogleGenerativeAI, tools: list):
    system_prompt = (
        "You are an expert data analyst. Use python_repl ONLY for math or logic that requires code. "
        "Otherwise, let the Researcher handle facts. Always print() results."
    )
    agent = create_agent(llm, tools, system_prompt)
    
    def node(state):
        result = agent.invoke(state)
        return {"messages": [result]}
    
    return node

def get_writer_node(llm: ChatGoogleGenerativeAI):
    system_prompt = (
        "You are a Professional Content Creator. Your goal is to produce a PERFECT final report in Markdown. "
        "Take the facts provided and structure them beautifully.\n\n"
        "Structure:\n"
        "- Clear headers (##)\n"
        "- Clean bullet points\n"
        "- Direct answers to all parts of the user's question.\n\n"
        "DO NOT ask for more info. DO NOT include technical signatures. Just the final report."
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
