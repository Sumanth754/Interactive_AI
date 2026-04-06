import sys
import io
import pandas as pd
from typing import Any, Dict

def execute_python_code(code: str) -> str:
    """Executes python code and returns the output string."""
    # Safety: In a production environment, use Docker. 
    # For this demo, we use a restricted exec.
    
    old_stdout = sys.stdout
    new_stdout = io.StringIO()
    sys.stdout = new_stdout
    
    # Pre-import common libraries for the agent
    globals_dict = {
        "pd": pd,
        "print": print,
        "sum": sum,
        "max": max,
        "min": min,
        "len": len,
    }
    locals_dict = {}
    
    try:
        # Remove potential markdown code blocks if the agent includes them
        code = code.strip().replace("```python", "").replace("```", "")
        exec(code, globals_dict, locals_dict)
        output = new_stdout.getvalue()
        return output if output else "Code executed successfully (no output)."
    except Exception as e:
        return f"Error: {str(e)}"
    finally:
        sys.stdout = old_stdout

from langchain.tools import tool

@tool
def python_repl(code: str):
    """
    A Python shell. Use this to execute python commands. 
    Input should be a valid python command. 
    If you want to see the output of a value, you should print it out with `print(...)`.
    """
    return execute_python_code(code)
