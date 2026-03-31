from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from .state import AgentState
from agents.supervisor import get_supervisor_node
from agents.workers import get_researcher_node, get_coder_node, get_writer_node
from tools.search import get_search_tool, get_wiki_tool
from tools.sandbox import python_repl

def create_workflow(llm: ChatGoogleGenerativeAI):
    """Creates the LangGraph workflow for TaskMaster AI."""
    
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
    
    # Tool nodes for executing tool calls
    researcher_tool_node = ToolNode(researcher_tools)
    coder_tool_node = ToolNode(coder_tools)
    
    # Define the graph
    workflow = StateGraph(AgentState)
    
    # Add nodes to the graph
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("RESEARCHER", researcher_node)
    workflow.add_node("CODER", coder_node)
    workflow.add_node("WRITER", writer_node)
    
    # Add tool nodes
    workflow.add_node("researcher_tools", researcher_tool_node)
    workflow.add_node("coder_tools", coder_tool_node)

    # Human approval node (this will be handled by Streamlit by stopping the graph)
    def human_approval(state):
        return state

    workflow.add_node("human_approval", human_approval)
    
    # Define edges
    # Supervisor decides who to call
    workflow.set_entry_point("supervisor")
    
    # Routing logic from supervisor
    def router(state):
        next_agent = state.get("next")
        print(f"  [Router]: Routing to {next_agent}")
        if hasattr(next_agent, "next"):
            return next_agent.next
        return str(next_agent)
    
    workflow.add_conditional_edges(
        "supervisor",
        router,
        {
            "RESEARCHER": "RESEARCHER",
            "CODER": "CODER",
            "WRITER": "WRITER",
            "FINISH": END,
        }
    )
    
    # Worker logic: if they call a tool, go to tool node, otherwise go back to supervisor
    def researcher_router(state):
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            print("  [Researcher Router]: Calling Tool")
            return "call_tool"
        print("  [Researcher Router]: Going back to Supervisor")
        return "go_back"
    
    workflow.add_conditional_edges(
        "RESEARCHER",
        researcher_router,
        {
            "call_tool": "researcher_tools",
            "go_back": "supervisor"
        }
    )
    
    # For CODER and WRITER, we want human approval
    def coder_router(state):
        last_message = state["messages"][-1]
        if last_message.tool_calls:
            return "ask_approval"
        return "go_back"
    
    workflow.add_conditional_edges(
        "CODER",
        coder_router,
        {
            "ask_approval": "human_approval",
            "go_back": "supervisor"
        }
    )

    def writer_router(state):
        return "ask_approval"

    workflow.add_conditional_edges(
        "WRITER",
        writer_router,
        {
            "ask_approval": "human_approval"
        }
    )

    # Human approval node logic
    def after_approval_router(state):
        if state.get("approved"):
            # Determine where we were going
            last_message = state["messages"][-1]
            if last_message.tool_calls:
                return "coder_tools"
            return "supervisor" # Finished writing, back to supervisor to FINISH
        return "supervisor" # Denied, go back to supervisor

    workflow.add_conditional_edges(
        "human_approval",
        after_approval_router,
        {
            "coder_tools": "coder_tools",
            "supervisor": "supervisor"
        }
    )
    
    # Tool nodes always return to the worker that called them
    workflow.add_edge("researcher_tools", "RESEARCHER")
    workflow.add_edge("coder_tools", "CODER")
    
    # Memory for the graph (MemorySaver is useful for HITL)
    from langgraph.checkpoint.memory import MemorySaver
    memory = MemorySaver()

    return workflow.compile(checkpointer=memory, interrupt_before=["human_approval"])
