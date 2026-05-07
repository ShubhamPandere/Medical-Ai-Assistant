from core._pipeline_common import generate_medical_report, get_llm
from pipelines.rag_pipeline import retrieve_context, format_context
from utils.tavily_utils import get_medical_tools
from utils.entity_extractor import extract_and_normalize_entities
from core.schemas import MedicalReport

def run_agentic_rag_pipeline(text: str):
    # 1. Static Context (Local PDF Vector Store)
    docs = retrieve_context(text)
    vector_context = format_context(docs)
    
    # 2. Clinical Extraction
    formal_entities = extract_and_normalize_entities(text)
    entities_str = ", ".join(formal_entities)
    combined_context = vector_context
    
    # 3. Autonomous Reasoning Loop
    llm = get_llm("groq")
    tools = get_medical_tools()
    if llm is None:
        print("Agentic RAG: Tool-capable LLM unavailable. Falling back to grounded local evidence.")
        return generate_medical_report(text, "agentic_rag", context=combined_context)

    llm_with_tools = llm.bind_tools(tools)
    
    system_msg = (
        "You are an expert Medical Research Agent. Analyze the patient transcript "
        "and these clinical entities. If the case involves rare conditions, "
        "new drug interactions, or requires the latest clinical guidelines from the web, "
        "use the 'search_medical_web' tool. If the local context is sufficient, proceed."
    )
    
    print(f"Agentic RAG: Analyzing entities [{entities_str}] to decide if search is needed...")
    
    try:
        # The agent looks at the extracted entities to make a choice
        response = llm_with_tools.invoke([
            ("system", system_msg),
            ("human", f"Transcript: {text}\n\nClinical Entities: {entities_str}\n\nLocal Evidence: {vector_context}")
        ])
        
        live_context = ""
        agent_decision = "Local clinical knowledge is sufficient."
        
        # Check if the Agent decided to call Tavily
        if response.tool_calls:
            for tool_call in response.tool_calls:
                # We use the Tool's query, but it will likely be based on our entities
                search_query = tool_call['args'].get('query', entities_str)
                print(f"Agentic RAG: Decision -> LIVE SEARCH for '{search_query}'")
                tool_output = tools[0].invoke({"query": search_query})
                live_context += f"\n\n### 🌐 LIVE WEB EVIDENCE:\n{tool_output}"
                agent_decision = f"Triggered live web search for: {search_query}"
        else:
            print("Agentic RAG: Decision -> Use Local Evidence.")

        # 4. Final Synthesis
        combined_context = f"{vector_context}\n{live_context}".strip()
        report = generate_medical_report(text, "agentic_rag", context=combined_context)
        
        # Track the agent's thought process
        report.thought_process = (
            f"### 🧠 Autonomous Agent Logic\n"
            f"**Extracted Entities:** {entities_str}\n"
            f"**Agent Decision:** {agent_decision}\n\n"
            f"{report.thought_process or ''}"
        )
        
        return report

    except Exception as e:
        print(f"Agentic Loop Error: {e}. Falling back to standard RAG.")
        return generate_medical_report(text, "agentic_rag", context=vector_context)
