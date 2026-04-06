import os
import time
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
from graph.builder import create_workflow
from dotenv import load_dotenv

# Load .env
load_dotenv()

# Use 2026 Latest Model
MODEL_NAME = "models/gemini-2.5-flash"

def test_workflow(query):
    print(f"\n--- Testing Query: {query} ---")
    
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("[Error]: GOOGLE_API_KEY not found in .env!")
        return

    try:
        # Initialize the high-speed engine
        llm = ChatGoogleGenerativeAI(
            model=MODEL_NAME, 
            api_key=api_key,
            temperature=0,
            max_retries=5
        )
        
        # Build the graph
        workflow = create_workflow(llm)
        config = {"configurable": {"thread_id": "test_session_v2"}}
        
        print("[Status]: Orchestrating multi-agent reasoning...")
        
        # Execute streaming logic
        events = workflow.stream(
            {"messages": [HumanMessage(content=query)]},
            config,
            stream_mode="updates"
        )
        
        for event in events:
            for node_name, values in event.items():
                print(f"  [Active Agent]: {node_name}")
                if "messages" in values:
                    last_msg = values["messages"][-1]
                    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                        print(f"    -> Using Tool: {last_msg.tool_calls[0]['name']}")
        
        # Final result extraction
        final_state = workflow.get_state(config)
        msgs = final_state.values.get("messages", [])
        
        final_ai_msg = None
        for m in reversed(msgs):
            if isinstance(m, AIMessage) and not getattr(m, 'tool_calls', []) and m.content:
                final_ai_msg = m
                break
        
        if final_ai_msg:
            print("\n" + "="*40)
            print("🚀 FINAL PERFECT OUTPUT:")
            print("="*40)
            print(final_ai_msg.content)
            print("="*40)
        else:
            print("\n[Warning]: Task complete, but no final synthesis found. Check logs.")
            
    except Exception as e:
        print(f"\n[System Error]: {str(e)}")

if __name__ == "__main__":
    # Test with a multi-step query requiring research and synthesis
    test_workflow("Who won the most recent Oscar for Best Actor and what is their most famous movie?")
