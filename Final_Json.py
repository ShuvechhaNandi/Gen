# =============================
# Streamlit App: General CSV Agent with Enhanced Plotting
# =========================================================
# This application creates a general-purpose, schema-aware
# CSV agent using LangChain and Streamlit.
#
# Enhanced with JSON plot extraction and custom visualization capabilities.
# =========================================================

from dotenv import load_dotenv
load_dotenv(dotenv_path=".env")

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os
from typing import Dict, Any, List, Optional
# --- Column Mapper imports ---
import json
import numpy as np
from sentence_transformers import SentenceTransformer


# --- SAP AI Core Orchestration imports ---
from gen_ai_hub.orchestration.models.message import SystemMessage, UserMessage
from gen_ai_hub.orchestration.models.template import Template, TemplateValue
from gen_ai_hub.orchestration.models.llm import LLM
from gen_ai_hub.orchestration.models.config import OrchestrationConfig
from gen_ai_hub.orchestration.service import OrchestrationService
from gen_ai_hub.orchestration.exceptions import OrchestrationError

# --- SAP AI Core LangChain proxy imports ---
from gen_ai_hub.proxy.core.proxy_clients import get_proxy_client
from gen_ai_hub.proxy.langchain.openai import ChatOpenAI

# --- LangChain agent imports ---
from langchain.agents import initialize_agent, Tool
from langchain.chains.conversation.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate

# --- Custom Tools ---
from calculator_tool import calculator_func
from dataframe_tool import dataframe_tool
from my_python_repl_tool import python_repl_func
from enhance_plot_tool import enhanced_plot_tool_wrapper
from Visualization import CustomVisualizationTool

# Initialize custom visualization tool
viz_tool = CustomVisualizationTool()


# =============================
# Streamlit Setup
# =============================
st.set_page_config(page_title="CSV Agent with Enhanced Plotting", layout="wide")
st.title("🤖 General CSV Agent with Enhanced Plotting")
st.markdown("Upload a CSV file and start a conversation with your data. Now with JSON plot extraction and custom visualizations!")

# Set up LangChain LLM and memory
memory = ConversationBufferWindowMemory(
    memory_key='chat_history',
    return_messages=True,
    k=5
)

BASE_URL = os.getenv("AICORE_BASE_URL")
DEPLOYMENT_ID = os.getenv("ORCHESTRATION_DEPLOYMENT_ID")



# =============================
# 1️⃣ Orchestration (Safety Layer)
# =============================
SYSTEM_PROMPT = """
You are a safety layer. 
- Analyze the user query.
- If harmful/unsafe, stop it.
- If safe, return cleaned query for agent to process.
"""

def run_orchestration(user_query: str):
    template = Template(
        messages=[SystemMessage(SYSTEM_PROMPT), UserMessage("{{?user_query}}")]
    )
    llm_orchestration = LLM(name="gpt-5", version="latest")
    config = OrchestrationConfig(template=template, llm=llm_orchestration)
    service = OrchestrationService(
        api_url=f"{BASE_URL}/inference/deployments/{DEPLOYMENT_ID}",
        config=config
    )
    try:
        response = service.run(
            config=config,
            template_values=[TemplateValue(name="user_query", value=user_query)]
        )
        return response.orchestration_result.choices[0].message.content
    except OrchestrationError as e:
        if "response was filtered" in str(e):
            return "UNSAFE_PROMPT_FLAGGED"
        else:
            raise e

# 2️⃣ Schema Loader + Column Mapper
# =============================
@st.cache_resource
def get_sentence_model():
    """Load and cache the SentenceTransformer model."""
    return SentenceTransformer("all-MiniLM-L6-v2")

def load_schema_and_embeddings(json_path: str):
    """Load JSON schema, build semantic descriptions, and precompute column embeddings."""
    with open(json_path, "r") as f:
        schema = json.load(f)
    fields = schema["fields"]

    columns, descriptions = [], []
    for field_key, field_info in fields.items():
        col_name = field_info.get("name", field_key)
        desc = field_info.get("description", "")
        col_text = f"{col_name} ({field_key}): {desc}"

        if "enum" in field_info:
            col_text += " | Values: " + ", ".join(field_info["enum"])
        if "examples" in field_info:
            col_text += " | Examples: " + ", ".join(field_info["examples"])

        columns.append(field_key)
        descriptions.append(col_text)

    model = SentenceTransformer("all-MiniLM-L6-v2")
    col_embeddings = model.encode(descriptions, normalize_embeddings=True)

    return schema, columns, col_embeddings, descriptions

@st.cache_resource
def get_sentence_model():
    """Load and cache the SentenceTransformer model."""
    return SentenceTransformer("all-MiniLM-L6-v2")


def find_best_column(user_query: str, descriptions: List[str], col_embeddings, columns: List[str]):
    """Find the best matching column for a user query using semantic similarity."""
    model = get_sentence_model()
    query_emb = model.encode([user_query], normalize_embeddings=True)
    scores = np.dot(col_embeddings, query_emb.T).squeeze()
    best_idx = int(np.argmax(scores))
    return columns[best_idx], descriptions[best_idx], float(scores[best_idx])

# =============================
# 4️⃣ Custom Tool Wrappers (Updated)
# =============================
def dataframe_tool_wrapper(expr: str, operation: str = None) -> str:
    """
    Executes a pandas query on the DataFrame and forwards numeric/categorical results
    to the Calculator tool with the operation provided by the agent.
    """
    if 'df' not in st.session_state or st.session_state['df'] is None:
        return "Error: No CSV file uploaded yet."
    df_copy = st.session_state['df'].copy()
    result = dataframe_tool(expr, df_copy)

    action = result.get("action")
    output = result.get("output")

    if action == "Calculator":
        data = result.get("raw_values")
        # Use the operation provided by the agent, default to 'none'
        return calculator_func(data, operation or "none")
    elif action == "result":
        return output
    elif action == "error":
        return output

    return str(result)


# =============================
# 5️⃣ Dynamic Agent Initialization (Updated)
# =============================
proxy_client = get_proxy_client("gen-ai-hub")
llm = ChatOpenAI(proxy_model_name="gpt-4o", proxy_client=proxy_client)

BASE_PROMPT = PromptTemplate.from_template("""
    You are a highly intelligent and helpful CSV data analysis agent with enhanced plotting capabilities.
    You have access to:
    - A pandas DataFrame named `df`
    - A JSON schema describing the columns: {schema}
    
    Rules:
    - If the user refers to a column indirectly, use the Column-Mapper tool to resolve it.
    - Always use exact DataFrame column names in pandas expressions.
    - When filtering by dates, always use `datetime.datetime.now()` for today.
      DO NOT substitute fixed example dates like `datetime.datetime(2023, 10, 28)`.
    - When users ask for plots, you can generate matplotlib code that will be automatically converted 
    to custom visualizations with JSON configuration extraction.
    
    Conversation history:
    {chat_history}
    
    User: {input}
    Thought:
""")


def get_csv_agent():
    """
    Initializes and returns a conversational agent with enhanced plotting.
    """
    if 'df' not in st.session_state or st.session_state['df'] is None:
        return None
    df_copy = st.session_state['df'].copy()
    schema_json = "\n".join(st.session_state.descriptions)
    schema_sample = df.head(2).to_markdown()
    schema = f"JSON Schema:\n{schema_json}\n\nSample Data:\n{schema_sample}"

    # Updated tools with enhanced plotting
    tools = [
        Tool(
            name="DataFrame-Query",
            func=lambda expr, operation=None: dataframe_tool_wrapper(expr, operation),
            description=f"""
                Use this tool to query the CSV dataframe `df`.
                Schema: {schema}

                Rules:
                - Agent decides which calculation to perform (sum, mean, pct, etc.)
                - If the query requires a plot, use the Enhanced-Plot tool.
                - Always generate valid pandas expressions.
            """
        ),
        Tool(
            name="Calculator",
            func=calculator_func,
            description="Performs all mathematical operations on lists or numbers returned by other tools. Use this for 100% accuracy on sums, means, etc. Input is a comma-separated list of numbers."
        ),
        Tool(
            name="Enhanced-Plot",
            func=enhanced_plot_tool_wrapper,
            description="""
                Creates enhanced plots with automatic JSON extraction and custom visualization.
                
                IMPORTANT: Provide ONLY raw Python matplotlib code, NO markdown formatting.
                
                Available variables: df (DataFrame), plt (matplotlib.pyplot), pd (pandas)
                
                The tool automatically:
                - Extracts plot configuration (type, data, labels, titles)
                - Saves configuration to JSON file with timestamp
                - Renders using custom visualization tool
                - Provides download option for JSON config
                
                Example input:
                plt.bar(df['category'], df['sales'])
                plt.xlabel('Category')
                plt.ylabel('Sales')
                plt.title('Sales by Category')
                
                DO NOT use markdown code blocks. Just provide raw Python plotting code.
            """
        ),
        Tool(
            name="PythonREPL",
            func=lambda code: python_repl_func(code,st.session_state['df'].copy()),
            description="""
                Execute complex Python code on `df`, like date conversions or custom calculations.
                Always use `datetime.datetime.now()` for today's date; do not hardcode dates.
                Example:
                import pandas as pd
                import datetime
                df['Last Date to Resolve'] = pd.to_datetime(df['Last Date to Resolve'])
                today = datetime.datetime.now()
                critical_past_deadline = df[(df['Risk Level'] == 'critical') & (df['Last Date to Resolve'] < today)]
                critical_past_deadline
                """

        ),
        Tool(
            name="Column-Mapper",
            func=lambda q: str(find_best_column(q,
                                               st.session_state.descriptions,
                                               st.session_state.col_embeddings,
                                               st.session_state.columns)),
            description="Maps natural language terms to the most relevant DataFrame column using JSON metadata."
        )

    ]
    
    # Create partial prompt with schema
    partial_prompt = BASE_PROMPT.partial(schema=schema)

    agent = initialize_agent(
        tools,
        llm,
        agent="zero-shot-react-description",
        verbose=True,
        memory=memory,
        handle_parsing_errors=True,
        agent_kwargs={"prompt": partial_prompt}
    )
    
    return agent

# =============================
# 6️⃣ Streamlit UI (Enhanced)
# =============================
# Load schema & embeddings once
if "col_embeddings" not in st.session_state:
    try: 
        schema, columns, col_embeddings, descriptions = load_schema_and_embeddings("/Users/I578406/Downloads/GenAI-main/description.json")
        st.session_state.schema = schema
        st.session_state.columns = columns
        st.session_state.col_embeddings = col_embeddings
        st.session_state.descriptions = descriptions

    except Exception as e:
        st.error(f"Schema load failed: {e}")


uploaded_file = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
        st.session_state['df'] = df
        st.session_state['csv_uploaded'] = True
        st.sidebar.success("CSV loaded successfully! Now you can ask questions.")
        st.dataframe(df.head())
        # reset chat/memory to avoid old context
        st.session_state.messages = []
        memory.clear()
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")
        st.session_state.df = None
        st.session_state.csv_uploaded = False
else:
    st.session_state.csv_uploaded = False

# Sidebar for saved configurations
with st.sidebar:
    if 'saved_plot_configs' in st.session_state and st.session_state.saved_plot_configs:
        st.subheader("📁 Saved Plot Configs")
        
        for i, saved_config in enumerate(reversed(st.session_state.saved_plot_configs[-5:])):  # Show last 5
            st.text(f"{saved_config['filename']}")
            if st.button(f"🔄 Re-render", key=f"rerender_{i}"):
                result = viz_tool.render_plot(saved_config['config'])
                st.success(f"Re-rendered: {result}")

# Main chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about your data..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            safe_query = run_orchestration(prompt)
            
            if safe_query == "UNSAFE_PROMPT_FLAGGED":
                response = "⚠️ The query was flagged as unsafe and could not be processed. Please rephrase your request."
                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
            else:
                agent = get_csv_agent()
                if agent:
                    try:
                        response = agent.invoke({"input": safe_query})
                        st.markdown(response['output'])
                        st.session_state.messages.append({"role": "assistant", "content": response['output']})
                    except Exception as e:
                        st.error(f"Agent Error: {e}")
                        st.session_state.messages.append({"role": "assistant", "content": f"Agent Error: {e}"})
                else:
                    st.warning("Please upload a CSV file first.")
                    st.session_state.messages.append({"role": "assistant", "content": "Please upload a CSV file first."})