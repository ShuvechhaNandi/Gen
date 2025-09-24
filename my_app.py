# =============================
# Streamlit App: General CSV Agent
# =========================================================
# This application creates a general-purpose, schema-aware
# CSV agent using LangChain and Streamlit.
#
# It allows users to upload any CSV file and interact with it
# through a conversational interface.
#
# The agent's knowledge is dynamically updated with the
# schema of the uploaded file, enabling it to understand
# the data's structure and respond accurately.
# =========================================================

from dotenv import load_dotenv
load_dotenv(dotenv_path=".env")

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import io
import os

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
from my_python_repl_tool import python_repl_func # Import the Python REPL tool

# =============================
# Streamlit Setup
# =============================
st.set_page_config(page_title="CSV Agent", layout="wide")
st.title("🤖 General CSV Agent")
st.markdown("Upload a CSV file and start a conversation with your data.")

# Set up LangChain LLM and memory (using a simple conversational memory)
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

# =============================
# 2️⃣ Custom Tool Wrappers
# =============================
def dataframe_tool_wrapper(expr: str) -> str:
    """
    Executes a pandas query on the DataFrame and forwards numerical
    or categorical results to the Calculator tool if needed.
    
    This function now handles the structured output from dataframe_tool.py.
    """
    if 'df' not in st.session_state or st.session_state['df'] is None:
        return "Error: No CSV file has been uploaded yet."

    df = st.session_state['df']
    result = dataframe_tool(expr, df)

    action = result.get("action")
    output = result.get("output")
    
    if action == "Calculator":
        data = result.get("raw_values")
        operation = result.get("operation")
        print(f"➡️ Forwarding to Calculator: operation='{operation}', data preview={data[:10]}")
        return f"FORWARD_TO_CALCULATOR: operation='{operation}', data={data}"
    
    elif action == "result":
        return output
        
    elif action == "error":
        return output
        
    # Fallback
    return str(result)

def plot_tool_wrapper(code: str) -> str:
    if 'df' not in st.session_state or st.session_state['df'] is None:
        return "Error: No CSV file has been uploaded yet."

    df = st.session_state['df']
    try:
        cleaned_code = code.strip()
        # Remove markdown code fences
        if cleaned_code.startswith("```"):
            cleaned_code = cleaned_code.replace("```python", "").replace("```", "").strip()

        # Strip redundant imports
        for bad_import in ["import seaborn", "import matplotlib", "import pandas"]:
            cleaned_code = "\n".join(
                line for line in cleaned_code.splitlines() if bad_import not in line
            )

        safe_builtins = {
            "range": range,
            "len": len,
            "min": min,
            "max": max,
            "sum": sum,
            "abs": abs,
            "__import__": __import__,
        }

        exec_globals = {
            "__builtins__": safe_builtins,
            "pd": pd,
            "plt": plt,
            "sns": sns,
            "df": df,
        }

        exec(cleaned_code, exec_globals, {})

        st.pyplot(plt.gcf())
        plt.clf()
        return "✅ Plot generated successfully."

    except Exception as e:
        return f"❌ Plotting Error: {e}\nCode received:\n{cleaned_code}"


# =============================
# 3️⃣ Dynamic Agent Initialization
# =============================
proxy_client = get_proxy_client("gen-ai-hub")
llm = ChatOpenAI(proxy_model_name="gpt-4o", proxy_client=proxy_client)

# Define the base prompt template here
BASE_PROMPT = PromptTemplate.from_template("""
    You are a highly intelligent and helpful CSV data analysis agent.
    You have access to a pandas DataFrame named `df` with the following schema and data types:
    {schema}
    
    Answer the user's questions as best as you can. You should only use the tools provided.
    Your final answer should be insightful and in natural language.
    
    Begin!
    
    Conversation history:
    {chat_history}
    
    User: {input}
    Thought:
""")

def get_csv_agent():
    """
    Initializes and returns a conversational agent.
    The agent's persona and tools are dynamically
    updated with the current CSV's schema.
    """
    if 'df' not in st.session_state or st.session_state['df'] is None:
        return None

    df = st.session_state['df']
    schema = df.head(2).to_markdown()

    # Define the tools
    tools = [
        Tool(
            name="DataFrame-Query",
            func=dataframe_tool_wrapper,
            description=f"""
                Use this tool to query the CSV dataframe `df`.
                Schema: {schema}

                Rules:
                - If the query requires a calculation, return the raw data and let the Calculator tool handle the math.
                - If the query requires a plot, do not return a final answer. Instead, use the Matplotlib-Plot tool.
                - Always generate valid pandas expressions.
            """
        ),
        Tool(
            name="Calculator",
            func=calculator_func,
            description="Performs all mathematical operations on lists or numbers returned by other tools. Use this for 100% accuracy on sums, means, etc. Input is a comma-separated list of numbers."
        ),
        Tool(
            name="Matplotlib-Plot",
            func=plot_tool_wrapper,
            description="""
                Creates plots using Python matplotlib code.
                
                IMPORTANT: Provide ONLY raw Python code, NO markdown formatting.
                
                Available variables: df (DataFrame), plt (matplotlib.pyplot), pd (pandas)
                
                Example input:
                plt.bar(['A', 'B'], [10, 20])
                plt.xlabel('Categories')
                plt.ylabel('Values')
                plt.title('My Chart')
                
                DO NOT use markdown code blocks like ```python or ```.
                Just provide the raw Python plotting code.
            """

        ),
        Tool(
            name="PythonREPL",
            func=lambda code: python_repl_func(code, st.session_state['df']),
            description="""
                Useful for executing complex, multi-line Python code.
                This should be used for operations that cannot be done with a single pandas expression,
                such as datetime conversions, complex data reshaping, or custom loops.
                The dataframe is available as `df`.
                Example: `df['date'] = pd.to_datetime(df['date'])`
            """
        )
    ]
    
    # Create a partial prompt that pre-fills the schema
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
# 4️⃣ Streamlit UI (Main Loop)
# =============================
uploaded_file = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
        st.session_state['df'] = df
        st.session_state['csv_uploaded'] = True
        st.sidebar.success("CSV loaded successfully! Now you can ask questions.")
        st.dataframe(df.head())
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")
        st.session_state.df = None
        st.session_state.csv_uploaded = False
else:
    st.session_state.csv_uploaded = False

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
                        # ✅ Only pass the 'input' key. Memory handles 'chat_history'.
                        # The 'schema' is now part of the agent's initialization.
                        response = agent.invoke({"input": safe_query})
                        st.markdown(response['output'])
                        st.session_state.messages.append({"role": "assistant", "content": response['output']})
                    except Exception as e:
                        st.error(f"Agent Error: {e}")
                        st.session_state.messages.append({"role": "assistant", "content": f"Agent Error: {e}"})
                else:
                    st.warning("Please upload a CSV file first.")
                    st.session_state.messages.append({"role": "assistant", "content": "Please upload a CSV file first."})
