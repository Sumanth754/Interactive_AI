from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from .state import AgentState
from agents.supervisor import get_supervisor_node
from agents.workers import get_researcher_node, get_coder_node, get_writer_node
from tools.search import get_search_tool, get_wiki_tool
from tools.sandbox import python_repl

def create_workflow(llm: ChatGoogleGenerativeAI, checkpointer=None):
    """Creates a fully autonomous LangGraph workflow for TaskMaster AI."""
    
    # Initialize tools
    search_tool = get_search_tool()
    wiki_tool = get_wiki_tool()
    researcher_tools = [search_tool, wiki_tool]
    coder_tools = [python_repl]
    
    # Initialize nodes
    supervisor_node = get_supervisor_node(llm)
    researcher_node = get_researcher_node(llm, researcher_tools)
    coder_node = get_coder_node(llm, coder_tools)
    writer_node = get_writer_node(llm)
    
    # Tool nodes
    researcher_tool_node = ToolNode(researcher_tools)
    coder_tool_node = ToolNode(coder_tools)
    
    # Define the graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("RESEARCHER", researcher_node)
    workflow.add_node("CODER", coder_node)
    workflow.add_node("WRITER", writer_node)
    workflow.add_node("researcher_tools", researcher_tool_node)
    workflow.add_node("coder_tools", coder_tool_node)

    # Set entry point
    workflow.set_entry_point("supervisor")
    
    # Supervisor Router
    def router(state):
        next_agent = state.get("next")
        if next_agent == "FINISH":
            return END
        return str(next_agent)
    
    workflow.add_conditional_edges("supervisor", router)
    
    # Worker Routers (DIRECT PATH - NO APPROVAL)
    def researcher_router(state):
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "researcher_tools"
        return "supervisor"
    
    workflow.add_conditional_edges("RESEARCHER", researcher_router)
    
    def coder_router(state):
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "coder_tools"
        return "supervisor"
    
    workflow.add_conditional_edges("CODER", coder_router)

    # Writer always goes back to supervisor to FINISH
    workflow.add_edge("WRITER", "supervisor")
    
    # Tool nodes always return to the worker that called them
    workflow.add_edge("researcher_tools", "RESEARCHER")
    workflow.add_edge("coder_tools", "CODER")
    
    # Persistent Memory
    if checkpointer is None:
        from langgraph.checkpoint.memory import MemorySaver
        checkpointer = MemorySaver()

    # COMPILE WITHOUT INTERRUPTS (Instant Response Mode)
    return workflow.compile(checkpointer=checkpointer)
