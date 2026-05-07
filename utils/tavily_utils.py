from __future__ import annotations

from typing import Any, Type

from core.config import CONFIG

try:
    from pydantic import BaseModel, Field
except ModuleNotFoundError:  # pragma: no cover
    BaseModel = object  # type: ignore[assignment]

    def Field(*args, **kwargs):  # type: ignore[override]
        return None

try:
    from langchain_core.tools import BaseTool
except ModuleNotFoundError:  # pragma: no cover
    class BaseTool:  # type: ignore[override]
        name: str = ""
        description: str = ""

        def invoke(self, args: dict[str, Any]) -> str:
            return self._run(**args)

try:
    from langchain_community.tools.tavily_search import TavilySearchResults
except ModuleNotFoundError:  # pragma: no cover
    TavilySearchResults = None  # type: ignore[assignment]


class MedicalSearchInput(BaseModel):
    query: str = Field(description="The medical symptoms or condition to search for")


class MedicalSearchTool(BaseTool):
    name: str = "search_medical_web"
    description: str = "Search official medical sources (CDC, WHO, MedlinePlus) for live evidence about symptoms or drugs."
    args_schema: Type[BaseModel] = MedicalSearchInput

    def _run(self, query: str) -> str:
        if not CONFIG.tavily_api_key:
            return "Tavily API key missing. Cannot search."
        if TavilySearchResults is None:
            return "Tavily dependencies are not installed. Cannot search."

        clean_query = query.strip()
        if len(clean_query) > 150:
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
                    content = res.get("content", res.get("snippet", "No snippet available"))
                    output.append(f"Source: {res.get('url')}\nContent: {content}")
                else:
                    output.append(str(res))
            return "\n\n".join(output)
        except Exception as e:
            return f"Search failed (HTTP 400/Limit): {str(e)}"


def get_medical_tools():
    return [MedicalSearchTool()]
