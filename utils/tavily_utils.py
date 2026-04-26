from __future__ import annotations

import re
from typing import Any, Type
from langchain_core.tools import BaseTool
from langchain_community.tools.tavily_search import TavilySearchResults
from core.config import CONFIG
from pydantic import BaseModel, Field

class MedicalSearchInput(BaseModel):
    query: str = Field(description="The medical symptoms or condition to search for")

class MedicalSearchTool(BaseTool):
    name: str = "search_medical_web"
    description: str = "Search official medical sources (CDC, WHO, MedlinePlus) for live evidence about symptoms or drugs."
    args_schema: Type[BaseModel] = MedicalSearchInput

    def _run(self, query: str) -> str:
        if not CONFIG.tavily_api_key:
            return "Tavily API key missing. Cannot search."
        
        # --- QUERY OPTIMIZATION ---
        # If the query is too long (like a transcript), extract the first 100 chars or first few words
        # In a real agent, the LLM does this, but for the "Explicit Test" we do it here.
        clean_query = query.strip()
        if len(clean_query) > 150:
            # Simple heuristic: take the first sentence or first 100 chars
            clean_query = clean_query[:120] + "..."
            
        medical_query = f"{clean_query} site:medlineplus.gov OR site:cdc.gov OR site:who.int"
        
        print(f"DEBUG: Optimized Tavily Query: {medical_query}")
        
        try:
            search = TavilySearchResults(api_key=CONFIG.tavily_api_key, max_results=3)
            results = search.invoke(medical_query)
            
            if not results:
                return "No relevant medical evidence found for this query."
                
            output = []
            for res in results:
                if isinstance(res, dict):
                    content = res.get('content', res.get('snippet', 'No snippet available'))
                    output.append(f"Source: {res.get('url')}\nContent: {content}")
                else:
                    output.append(str(res))
            return "\n\n".join(output)
        except Exception as e:
            return f"Search failed (HTTP 400/Limit): {str(e)}"

def get_medical_tools():
    return [MedicalSearchTool()]
