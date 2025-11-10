import os

from agent.tools_and_schemas import SearchQueryList, Reflection, QueryOrResponse
from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langgraph.types import Send
from langgraph.graph import StateGraph
from langgraph.graph import START, END
from langchain_core.runnables import RunnableConfig
from google.genai import Client

from agent.state import (
    OverallState,
    QueryGenerationState,
    ReflectionState,
    WebSearchState,
)
from agent.configuration import Configuration
from agent.prompts import (
    get_current_date,
    query_writer_instructions,
    web_searcher_instructions,
    reflection_instructions,
    answer_instructions,
    answer_from_context_instructions,
    query_or_respond_instructions,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from agent.utils import (
  get_citations,
  get_research_topic,
  insert_citation_markers,
  resolve_urls,
)

from langchain_google_community import VertexAISearchSummaryTool
from langchain_google_community.vertex_ai_search import VertexAISearchRetriever
from google.adk.tools import VertexAiSearchTool
from urllib.parse import unquote
load_dotenv()

if os.getenv("GEMINI_API_KEY") is None:
    raise ValueError("GEMINI_API_KEY is not set")
genai_client = Client(api_key=os.getenv("GEMINI_API_KEY"))
# Load Vertex AI Search configuration from environment variables
PROJECT_ID = os.getenv("VERTEX_PROJECT_ID", "357051430630")
LOCATION_ID = os.getenv("VERTEX_LOCATION_ID", "global")
DATA_STORE_ID = os.getenv("VERTEX_DATA_STORE_ID", "standby-ai-search-data-store_1750649479235")

# Initialize retriever
retriever = VertexAISearchRetriever(
    project_id=PROJECT_ID,
    location_id=LOCATION_ID,
    data_store_id=DATA_STORE_ID,
    max_documents=10,
    max_extractive_answer_count=5,
)
DATA_STORE_PATH = f"projects/{PROJECT_ID}/locations/{LOCATION_ID}/collections/default_collection/dataStores/{DATA_STORE_ID}"
# Initialize Vertex AI Search tool
vertexAiSearchTool = VertexAiSearchTool(
    data_store_id=DATA_STORE_PATH,
)
# Initialize Vertex AI Search tool
vertexAISearchSummaryTool = VertexAISearchSummaryTool(
    name="vertex_ai_search_summary",
    description="Searches and summarizes information from Vertex AI Search data store",
    project_id=PROJECT_ID,
    location_id=LOCATION_ID,
    data_store_id=DATA_STORE_ID,
    max_documents=10,
    max_extractive_answer_count=5,
)

# Nodes
def generate_query(state: OverallState, config: RunnableConfig) -> QueryGenerationState:
    """LangGraph node that generates search queries based on the User's question.

    Uses Gemini 2.0 Flash to create an optimized search queries for web research based on
    the User's question.

    Args:
        state: Current graph state containing the User's question
        config: Configuration for the runnable, including LLM provider settings

    Returns:
        Dictionary with state update, including search_query key containing the generated queries
    """
    configurable = Configuration.from_runnable_config(config)

    # check for custom initial search query count
    if state.get("initial_search_query_count") is None:
        state["initial_search_query_count"] = configurable.number_of_initial_queries

    # init Gemini 2.5 Flash
    llm = ChatGoogleGenerativeAI(
        model=configurable.query_generator_model,
        temperature=1.0,
        max_retries=2,
        max_output_tokens=10000,
        api_key=os.getenv("GEMINI_API_KEY"),
    )
    structured_llm = llm.with_structured_output(SearchQueryList)

    # Format the prompt
    current_date = get_current_date()
    formatted_prompt = query_writer_instructions.format(
        current_date=current_date,
        research_topic=get_research_topic(state["messages"]),
        number_queries=state["initial_search_query_count"],
    )
    # Generate the search queries
    result = structured_llm.invoke(formatted_prompt)
    return {"search_query": result.query}


def continue_to_web_research(state: QueryGenerationState):
    """LangGraph node that sends the search queries to the web research node.

    This is used to spawn n number of web research nodes, one for each search query.
    """
    return [
        Send("web_research", {"search_query": search_query, "id": int(idx)})
        for idx, search_query in enumerate(state["search_query"])
    ]


def get_clean_title(doc, idx):
    """
    Extract clean title from document.
    Priority: 1. URL-based title (cleaner), 2. page_content first line, 3. default

    Args:
        doc: Document object with page_content and metadata
        idx: Document index for fallback naming

    Returns:
        Clean title string (max 40 characters with ellipsis if truncated)
    """
    MAX_TITLE_LENGTH = 40
    metadata = doc.metadata if hasattr(doc, 'metadata') else {}

    def clean_and_truncate(text, max_len=MAX_TITLE_LENGTH):
        """Clean text and truncate with ellipsis if needed"""
        # Remove extra whitespace
        text = ' '.join(text.split())
        # Remove common prefixes/suffixes
        text = text.replace('- Help Me', '').replace('| Help Me', '').strip()
        # Truncate with ellipsis if too long
        if len(text) > max_len:
            return text[:max_len-3] + '...'
        return text

    # 1. Try extracting from URL (usually cleaner)
    try:
        source_url = metadata.get('source', metadata.get('link', ''))
        if source_url:
            # Extract last path segment from URL
            path = source_url.rstrip('/').split('/')[-1]
            # URL decode and clean special characters
            title = unquote(path).replace('-', ' ').replace('_', ' ').strip()

            # Clean up common patterns
            # Remove file extensions
            if '.' in title:
                title = title.rsplit('.', 1)[0]

            # If title is reasonable length (not too short, not too long)
            if 5 < len(title) < 100:
                return clean_and_truncate(title)
    except:
        pass

    # 2. Try extracting from page_content first line
    try:
        content = doc.page_content
        first_line = content.split('\n')[0].strip()

        # Split by common separators: " - ", " | ", " |", " >"
        for separator in [' - ', ' | ', ' |', ' >', ' – ']:
            if separator in first_line:
                title = first_line.split(separator)[0].strip()
                # Only use if it's a reasonable title length (not too long)
                if 5 < len(title) < 60:
                    return clean_and_truncate(title)

        # If no separator, only use if first line is short enough
        if 10 < len(first_line) < 50:
            return clean_and_truncate(first_line)
    except:
        pass

    # 3. Default fallback
    return f"자료 {idx + 1}"


def web_research(state: WebSearchState, config: RunnableConfig) -> OverallState:
    """LangGraph node that performs web research using Vertex AI Search.

    Executes a web search using Vertex AI Search to retrieve and summarize relevant information.

    Args:
        state: Current graph state containing the search query and research loop count
        config: Configuration for the runnable, including search API settings

    Returns:
        Dictionary with state update, including sources_gathered, research_loop_count, and web_research_results
    """
    # Use Vertex AI Search Retriever to search
    search_query = state["search_query"]
    documents = retriever.invoke(search_query)

    print(documents)
    # Extract sources from search results (documents)
    sources_gathered = []
    for idx, doc in enumerate(documents):
        # Extract metadata for source information
        metadata = doc.metadata if hasattr(doc, 'metadata') else {}
        source_url = metadata.get('source', metadata.get('link', ''))
        if source_url:  # Only add sources with valid URLs
            source = {
                "label": get_clean_title(doc, idx),
                "url": source_url
            }
            sources_gathered.append(source)

    # Format the result as text with numbered source citations
    # Combine document contents
    modified_text = "\n\n".join([doc.page_content for doc in documents if hasattr(doc, 'page_content')])

    # Add numbered citations to the text
    # Store source index for later reference mapping
    if sources_gathered:
        # Note: We'll use the global source index in finalize_answer
        # For now, just add a marker that sources are available
        modified_text = f"{modified_text}\n\n[SOURCES_AVAILABLE]"

    return {
        "sources_gathered": sources_gathered,
        "search_query": [state["search_query"]],
        "web_research_result": [modified_text],
    }


def reflection(state: OverallState, config: RunnableConfig) -> ReflectionState:
    """LangGraph node that identifies knowledge gaps and generates potential follow-up queries.

    Analyzes the current summary to identify areas for further research and generates
    potential follow-up queries. Uses structured output to extract
    the follow-up query in JSON format.

    Args:
        state: Current graph state containing the running summary and research topic
        config: Configuration for the runnable, including LLM provider settings

    Returns:
        Dictionary with state update, including search_query key containing the generated follow-up query
    """
    configurable = Configuration.from_runnable_config(config)
    # Increment the research loop count and get the reasoning model
    state["research_loop_count"] = state.get("research_loop_count", 0) + 1
    reasoning_model = state.get("reasoning_model", configurable.reflection_model)

    # Format the prompt
    current_date = get_current_date()
    formatted_prompt = reflection_instructions.format(
        current_date=current_date,
        research_topic=get_research_topic(state["messages"]),
        summaries="\n\n---\n\n".join(state["web_research_result"]),
    )
    # init Reasoning Model
    llm = ChatGoogleGenerativeAI(
        model=reasoning_model,
        temperature=1.0,
        max_retries=2,
        max_output_tokens=10000,
        api_key=os.getenv("GEMINI_API_KEY"),
    )
    result = llm.with_structured_output(Reflection).invoke(formatted_prompt)

    return {
        "is_sufficient": result.is_sufficient,
        "knowledge_gap": result.knowledge_gap,
        "follow_up_queries": result.follow_up_queries,
        "research_loop_count": state["research_loop_count"],
        "number_of_ran_queries": len(state["search_query"]),
    }


def evaluate_research(
    state: ReflectionState,
    config: RunnableConfig,
) -> OverallState:
    """LangGraph routing function that determines the next step in the research flow.

    Controls the research loop by deciding whether to continue gathering information
    or to finalize the summary based on the configured maximum number of research loops.

    Args:
        state: Current graph state containing the research loop count
        config: Configuration for the runnable, including max_research_loops setting

    Returns:
        String literal indicating the next node to visit ("web_research" or "finalize_summary")
    """
    configurable = Configuration.from_runnable_config(config)
    max_research_loops = (
        state.get("max_research_loops")
        if state.get("max_research_loops") is not None
        else configurable.max_research_loops
    )
    if state["is_sufficient"] or state["research_loop_count"] >= max_research_loops:
        return "finalize_answer"
    else:
        return [
            Send(
                "web_research",
                {
                    "search_query": follow_up_query,
                    "id": state["number_of_ran_queries"] + int(idx),
                },
            )
            for idx, follow_up_query in enumerate(state["follow_up_queries"])
        ]


def finalize_answer(state: OverallState, config: RunnableConfig):
    """LangGraph node that finalizes the answer.

    Two modes:
    1. With search results: Combines research with citations
    2. Without search results: Uses existing conversation context

    Args:
        state: Current graph state containing messages and optionally research results
        config: Configuration for the runnable

    Returns:
        Dictionary with messages containing the final answer
    """
    import re

    configurable = Configuration.from_runnable_config(config)
    reasoning_model = state.get("reasoning_model") or configurable.answer_model
    messages = state.get("messages", [])
    current_question = get_research_topic(messages)
    current_date = get_current_date()

    # Check if we have web research results
    web_research_results = state.get("web_research_result", [])
    has_search_results = len(web_research_results) > 0

    if has_search_results:
        # Mode 1: Answer with search results
        print("   📝 Finalizing answer with search results")

        # Build a deduplicated source list with numbered references
        unique_sources = []
        seen_urls = set()
        source_mapping = {}  # Maps SOURCE_X to actual source info

        for source in state["sources_gathered"]:
            if source["url"] not in seen_urls:
                source_idx = len(unique_sources) + 1
                source_mapping[f"SOURCE_{source_idx}"] = {
                    "label": source["label"],
                    "url": source["url"]
                }
                unique_sources.append(source)
                seen_urls.add(source["url"])

        # Format summaries with numbered source references
        formatted_summaries = []
        for summary in web_research_results:
            # Remove the [SOURCES_AVAILABLE] marker
            summary_text = summary.replace("[SOURCES_AVAILABLE]", "").strip()
            formatted_summaries.append(summary_text)

        # Add source reference list at the end
        source_references = "\n\n## Available Sources for Citation:\n"
        for source_key, source_info in source_mapping.items():
            source_references += f"[{source_key}]: {source_info['label']}\n"

        summaries_with_sources = "\n---\n\n".join(formatted_summaries) + source_references

        # Format the prompt
        formatted_prompt = answer_instructions.format(
            current_date=current_date,
            research_topic=current_question,
            summaries=summaries_with_sources,
        )

        # init Reasoning Model, default to Gemini 2.5 Flash
        llm = ChatGoogleGenerativeAI(
            model=reasoning_model,
            temperature=0,
            max_retries=2,
            max_output_tokens=10000,
            api_key=os.getenv("GEMINI_API_KEY"),
        )
        result = llm.invoke(formatted_prompt)

        # Post-process: Track used sources and add references section at the end
        final_content = result.content
        used_sources = []
        used_urls = set()

        # Find all [SOURCE_X] patterns to track used sources
        for source_key, source_info in source_mapping.items():
            pattern = f"\\[{source_key}\\]"
            if re.search(pattern, final_content):
                # Track used sources
                if source_info['url'] not in used_urls:
                    used_sources.append({
                        "label": source_info['label'],
                        "url": source_info['url'],
                        "source_key": source_key
                    })
                    used_urls.add(source_info['url'])

        # Replace [SOURCE_X] with numbered references [1], [2], etc.
        for idx, source in enumerate(used_sources, 1):
            pattern = f"\\[{source['source_key']}\\]"
            print(f"pattern : \\{pattern}")
            final_content = re.sub(pattern, f"[{idx}]", final_content)

        # Add references section at the end
        if used_sources:
            final_content += "\n\n---\n\n## 📚 참고 자료\n\n"
            for idx, source in enumerate(used_sources, 1):
                final_content += f"{idx}. [{source['label']}]({source['url']})\n"

        return {
            "messages": [AIMessage(content=final_content)],
            "sources_gathered": used_sources,
        }
    else:
        # Mode 2: Answer using existing conversation context
        print("   💭 Finalizing answer using existing conversation context")

        # Get previous answer from conversation history
        previous_answer = ""
        for msg in reversed(messages):
            if isinstance(msg, AIMessage):
                previous_answer = msg.content
                break

        # Format the prompt using answer_from_context_instructions
        formatted_prompt = answer_from_context_instructions.format(
            current_date=current_date,
            previous_answer=previous_answer,
            current_question=current_question,
        )

        llm = ChatGoogleGenerativeAI(
            model=reasoning_model,
            temperature=0.3,
            max_retries=2,
            max_output_tokens=10000,
            api_key=os.getenv("GEMINI_API_KEY"),
        )

        result = llm.invoke(formatted_prompt)

        return {
            "messages": [AIMessage(content=result.content)],
        }


def generate_query_or_respond(state: OverallState, config: RunnableConfig):
    """LangGraph node that decides whether to search or use existing context.

    Analyzes conversation history and current request to determine:
    - Generate search queries for new information (needs_search=True)
    - Use existing context for answer (needs_search=False)

    Args:
        state: Current graph state containing conversation messages
        config: Configuration for the runnable

    Returns:
        Dictionary with search_query list if needs_search=True, otherwise empty dict
    """
    configurable = Configuration.from_runnable_config(config)

    # Get conversation context
    messages = state.get("messages", [])
    current_question = get_research_topic(messages)

    # Format conversation history
    conversation_history = ""
    if len(messages) > 1:
        recent_msgs = messages[-5:] if len(messages) > 5 else messages
        conversation_history = "\n".join([
            f"{'User' if isinstance(msg, AIMessage) == False else 'Assistant'}: {msg.content[:300]}"
            for msg in recent_msgs
        ])
    else:
        conversation_history = "No previous conversation"

    # Check for custom initial search query count
    if state.get("initial_search_query_count") is None:
        state["initial_search_query_count"] = configurable.number_of_initial_queries

    # Format the prompt
    current_date = get_current_date()
    formatted_prompt = query_or_respond_instructions.format(
        current_date=current_date,
        conversation_history=conversation_history,
        current_question=current_question,
        number_queries=state["initial_search_query_count"],
    )

    # Use LLM to decide whether to search or use existing context
    llm = ChatGoogleGenerativeAI(
        model=configurable.query_generator_model,
        temperature=0.3,
        max_retries=2,
        max_output_tokens=10000,
        api_key=os.getenv("GEMINI_API_KEY"),
    )
    structured_llm = llm.with_structured_output(QueryOrResponse)
    result = structured_llm.invoke(formatted_prompt)

    print(f"🤖 Query or Respond Decision: needs_search={result.needs_search}")
    print(f"   Reasoning: {result.reasoning}")

    if result.needs_search:
        # Generate search queries
        search_queries = [query.query for query in result.search_queries]
        print(f"   → Generating {len(search_queries)} search queries")
        return {
            "search_query": search_queries,
            "needs_search_now": True,  # Mark that search is needed in THIS execution
            "current_queries": search_queries  # Store queries from THIS execution only
        }
    else:
        # No search needed - will go directly to finalize_answer with existing context
        print(f"   → Using existing context, will go to finalize_answer")
        return {
            "needs_search_now": False  # Mark that search is NOT needed in THIS execution
        }


def route_after_query_or_respond(state: OverallState):
    """Routing function after generate_query_or_respond node.

    Routes to either:
    - web_research (via Send): if search is needed in THIS execution
    - finalize_answer: if using existing context

    Args:
        state: Current graph state

    Returns:
        List of Send objects or "finalize_answer"
    """
    # Check the needs_search_now flag set by generate_query_or_respond
    needs_search = state.get("needs_search_now", False)

    if needs_search:
        # Use current_queries instead of trying to extract from accumulated search_query
        recent_queries = state.get("current_queries", [])

        if recent_queries:
            print(f"   → Routing to web_research with {len(recent_queries)} queries")
            # Return Send objects for parallel web research
            return [
                Send("web_research", {"search_query": query, "id": int(idx)})
                for idx, query in enumerate(recent_queries)
            ]

    print(f"   → Routing to finalize_answer (using existing context)")
    return "finalize_answer"


# Create our Agent Graph
builder = StateGraph(OverallState, config_schema=Configuration)

# Define the nodes we will cycle between
builder.add_node("generate_query_or_respond", generate_query_or_respond)
builder.add_node("web_research", web_research)
builder.add_node("reflection", reflection)
builder.add_node("finalize_answer", finalize_answer)

# Set the entrypoint as `generate_query_or_respond`
# This node decides whether to search or use existing context
builder.add_edge(START, "generate_query_or_respond")

# Route based on whether search queries were generated or using existing context
builder.add_conditional_edges(
    "generate_query_or_respond",
    route_after_query_or_respond,
    ["web_research", "finalize_answer"]
)

# Reflect on the web research
builder.add_edge("web_research", "reflection")

# Evaluate the research
builder.add_conditional_edges(
    "reflection", evaluate_research, ["web_research", "finalize_answer"]
)

# Finalize the answer
builder.add_edge("finalize_answer", END)

graph = builder.compile(name="pro-search-agent")
