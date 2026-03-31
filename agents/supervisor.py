from typing import TypedDict, Annotated, List, Literal, Sequence
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel, Field

# Define the routing options
options = ["FINISH", "RESEARCHER", "CODER", "WRITER"]

class Router(BaseModel):
    """Call this tool to decide which agent to call next or finish."""
    next: Literal["FINISH", "RESEARCHER", "CODER", "WRITER"] # type: ignore

def get_supervisor_node(llm: ChatGoogleGenerativeAI):
    """
    Creates a supervisor node that orchestrates the flow.
    """
    system_prompt = (
        "You are the high-speed supervisor of a multi-agent team. Your goal is to provide a "
        "PERFECT answer in the FEWEST steps possible.\n"
        "Team members:\n"
        "- RESEARCHER: Gathers facts RAPIDLY. Use for web search/wikipedia.\n"
        "- CODER: Use only for math/logic code.\n"
        "- WRITER: Synthesizes the final response.\n\n"
        "Guidelines:\n"
        "1. Do not loop. If the Researcher has provided the core facts, go IMMEDIATELY to the Writer.\n"
        "2. If you can answer directly from history, call WRITER immediately.\n"
        "3. Your target is a complete response in 2-3 turns max."
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="messages"),
        (
            "system",
            "Based on the conversation above, decide who should act next. "
            "Available options are: {options}. "
            "You must respond with a JSON object containing the 'next' field."
        ),
    ]).partial(options=", ".join(options))

    def supervisor_node(state):
        # We need to extract the messages from the state
        chain = prompt | llm.with_structured_output(Router)
        response = chain.invoke(state)
        print(f"  [Supervisor]: Next agent is {response.next}")
        # Return a dictionary to update the state
        return {"next": response.next}

    return supervisor_node
