import os
from langchain_tavily import TavilySearch
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

def get_search_tool():
    """Returns a tool for web searching using Tavily."""
    return TavilySearch(max_results=3)

def get_wiki_tool():
    """Returns a tool for searching Wikipedia."""
    api_wrapper = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=1000)
    return WikipediaQueryRun(api_wrapper=api_wrapper)
