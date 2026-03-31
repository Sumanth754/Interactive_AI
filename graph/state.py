from typing import TypedDict, Annotated, Sequence, List, Union
from langchain_core.messages import BaseMessage
import operator

class AgentState(TypedDict):
    """The state of the agent system."""
    # The list of messages in the conversation
    messages: Annotated[Sequence[BaseMessage], operator.add]
    # The next agent to call (set by supervisor)
    next: str
    # Whether user approval is required
    approval_required: bool
    # User's approval decision
    approved: bool
