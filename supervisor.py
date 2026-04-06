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
    reasoning: str = Field(description="Brief explanation of why this agent was chosen.")

def get_supervisor_node(llm: ChatGoogleGenerativeAI):
    """
    Creates an optimized supervisor node that orchestrates the flow with high precision.
    """
    system_prompt = (
        "You are the Lead Coordinator of TaskMaster AI, an elite multi-agent system. "
        "Your mission is to resolve user requests with maximum speed and absolute correctness.\n\n"
        "### YOUR TEAM:\n"
        "1. RESEARCHER: Expert at gathering real-time data using Tavily Search and Wikipedia. Use for facts, news, and external knowledge.\n"
        "2. CODER: Master of logic and mathematics. Use python_repl for calculations, data processing, or complex algorithms.\n"
        "3. WRITER: Professional communicator. Use to synthesize gathered data into a perfect, human-like final response.\n\n"
        "### STRATEGIC GUIDELINES:\n"
        "- DIRECT RESPONSE: If the request is simple (greetings, general chat), go straight to WRITER.\n"
        "- SEQUENTIAL LOGIC: Research first if data is missing, then Code if analysis is needed, then Write.\n"
        "- TERMINATION: Once a complete and optimal answer is ready, select FINISH.\n"
        "- EFFICIENCY: Do not loop between agents unnecessarily. If you have the data, finish the job.\n\n"
        "Respond with a clear logical path."
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="messages"),
        (
            "system",
            "Identify the next step. Options: {options}. "
            "Provide your decision in the structured output format."
        ),
    ]).partial(options=", ".join(options))

    def supervisor_node(state):
        # We use with_structured_output for guaranteed JSON compliance
        chain = prompt | llm.with_structured_output(Router)
        response = chain.invoke(state)
        
        # We can log the reasoning if we want, but for now we just return the 'next' field
        return {"next": response.next}

    return supervisor_node
