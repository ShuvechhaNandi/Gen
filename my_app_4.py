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
import json
import re
import os
from datetime import datetime
from typing import Dict, Any, List, Optional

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
# Enhanced Plot Tool Classes
# =============================
class PlotDataExtractor:
    """Mock matplotlib.pyplot and seaborn for JSON extraction."""
    
    def __init__(self):
        self.captured_data = {}
        self.plot_calls = []
        self.colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
        self.color_index = 0

        import seaborn as sns
        self.sns = sns
        self.original_heatmap = sns.heatmap
        self.sns.heatmap = self.mock_heatmap

    # --- Mock Matplotlib Methods ---
    def bar(self, x, height, **kwargs):
        data = {
            "plot_type": "bar",
            "x_data": self._convert_to_serializable(x),
            "y_data": self._convert_to_serializable(height),
            "color": kwargs.get("color", "#1f77b4")
        }
        self._register_call("bar", data)
        return self

    def plot(self, *args, **kwargs):
        if len(args) == 1:
            y_data = self._convert_to_serializable(args[0])
            x_data = list(range(len(y_data)))
        elif len(args) >= 2:
            x_data = self._convert_to_serializable(args[0])
            y_data = self._convert_to_serializable(args[1])
        else:
            x_data = y_data = []

        data = {
            "plot_type": "line",
            "x_data": x_data,
            "y_data": y_data,
            "color": kwargs.get("color", self.colors[self.color_index % len(self.colors)])
        }
        self._register_call("plot", data)
        self.color_index += 1
        return self

    def scatter(self, x, y, **kwargs):
        data = {
            "plot_type": "scatter",
            "x_data": self._convert_to_serializable(x),
            "y_data": self._convert_to_serializable(y),
            "color": kwargs.get("color", "#ff7f0e")
        }
        self._register_call("scatter", data)
        return self

    def pie(self, x, **kwargs):
        data = {
            "plot_type": "pie",
            "y_data": self._convert_to_serializable(x),
            "x_data": kwargs.get("labels", [f"Category {i+1}" for i in range(len(x))])
        }
        self._register_call("pie", data)
        return self

    def hist(self, x, **kwargs):
        data = {
            "plot_type": "histogram",
            "x_data": self._convert_to_serializable(x),
            "bins": kwargs.get("bins", 10)
        }
        self._register_call("hist", data)
        return self

    # --- Heatmap ---
    def mock_heatmap(self, data, **kwargs):
        self._register_call("heatmap", {
            "plot_type": "heatmap",
            "x_data": data.columns.tolist(),
            "y_data": data.index.tolist(),
            "z_data": data.values.tolist(),
            "cmap": kwargs.get("cmap", "YlGnBu"),
            "annot": kwargs.get("annot", False)
        })
        return None

    # --- Helpers ---
    def _register_call(self, plot_type, data):
        self.captured_data = data
        self.plot_calls.append((plot_type, data))

    def _convert_to_serializable(self, data):
        import numpy as np
        if hasattr(data, 'tolist'):
            return data.tolist()
        elif isinstance(data, (list, tuple, np.ndarray)):
            return [self._convert_item(d) for d in data]
        else:
            return self._convert_item(data)

    def _convert_item(self, item):
        if pd.isna(item):
            return None
        elif hasattr(item, 'item'):
            return item.item()
        elif isinstance(item, (datetime, pd.Timestamp)):
            return item.isoformat()
        else:
            return item

    def get_captured_data(self):
        # Multi-line plot handling
        if len(self.plot_calls) > 1 and all(c[0] == "plot" for c in self.plot_calls):
            return {
                "plot_type": "multi_line",
                "x_data": self.plot_calls[0][1]["x_data"],
                "data_series": [
                    {"data": c[1]["y_data"], "color": c[1].get("color", self.colors[i % len(self.colors)])}
                    for i, c in enumerate(self.plot_calls)
                ]
            }
        return self.captured_data

    def restore(self):
        self.sns.heatmap = self.original_heatmap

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
# 2️⃣ Enhanced Plot Tool Functions
# =============================
def detect_plot_type(code: str) -> str:
    """Detect plot type from matplotlib code."""
    code_lower = code.lower()
    
    if any(pattern in code_lower for pattern in ['plt.bar', 'ax.bar', '.bar(']):
        if 'bottom=' in code_lower:
            return "stacked_bar"
        return "bar"
    elif any(pattern in code_lower for pattern in ['plt.plot', 'ax.plot', '.plot(']):
        plot_calls = len(re.findall(r'(?:plt\.plot|ax\.plot)', code_lower))
        return "multi_line" if plot_calls > 1 else "line"
    elif any(pattern in code_lower for pattern in ['plt.scatter', 'ax.scatter', '.scatter(']):
        return "scatter"
    elif any(pattern in code_lower for pattern in ['plt.pie', 'ax.pie', '.pie(']):
        return "pie"
    elif any(pattern in code_lower for pattern in ['plt.hist', 'ax.hist', '.hist(']):
        return "histogram"
    else:
        return "bar"

def extract_labels_from_code(code: str) -> Dict[str, str]:
    """Extract title, xlabel, ylabel from matplotlib code."""
    labels = {}
    
    # Title patterns
    title_patterns = [
        r'plt\.title\([\'"]([^\'"]*)[\'"]',
        r'ax\.set_title\([\'"]([^\'"]*)[\'"]'
    ]
    for pattern in title_patterns:
        match = re.search(pattern, code)
        if match:
            labels["title"] = match.group(1)
            break
    
    # X-label patterns  
    xlabel_patterns = [
        r'plt\.xlabel\([\'"]([^\'"]*)[\'"]',
        r'ax\.set_xlabel\([\'"]([^\'"]*)[\'"]'
    ]
    for pattern in xlabel_patterns:
        match = re.search(pattern, code)
        if match:
            labels["xlabel"] = match.group(1)
            break
    
    # Y-label patterns
    ylabel_patterns = [
        r'plt\.ylabel\([\'"]([^\'"]*)[\'"]', 
        r'ax\.set_ylabel\([\'"]([^\'"]*)[\'"]'
    ]
    for pattern in ylabel_patterns:
        match = re.search(pattern, code)
        if match:
            labels["ylabel"] = match.group(1)
            break
    
    return labels

def save_plot_config_to_json(config: Dict[str, Any]) -> str:
    """Save plot configuration to JSON file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"plot_config_{timestamp}.json"
    
    try:
        # Save to file
        with open(filename, 'w') as f:
            json.dump(config, f, indent=2, default=str)
        
        # Save to session state for UI access
        if 'saved_plot_configs' not in st.session_state:
            st.session_state.saved_plot_configs = []
        
        st.session_state.saved_plot_configs.append({
            'filename': filename,
            'config': config,
            'timestamp': datetime.now()
        })
        
        return filename
        
    except Exception as e:
        st.error(f"Could not save JSON file: {e}")
        return f"Error: {e}"

# =============================
# 3️⃣ Enhanced Plot Tool Wrapper
# =============================

def enhanced_plot_tool_wrapper(code: str) -> str:
    """
    Enhanced plot wrapper that safely executes matplotlib/seaborn code,
    extracts JSON configuration, and renders using the custom visualization tool.
    """
    if 'df' not in st.session_state or st.session_state['df'] is None:
        return "Error: No CSV file has been uploaded yet."

    df = st.session_state['df']

    try:
        # --- Clean code ---
        cleaned_code = code.strip()
        if cleaned_code.startswith('```python'):
            cleaned_code = cleaned_code.replace('```python', '').replace('```', '').strip()
        elif cleaned_code.startswith('```'):
            cleaned_code = cleaned_code.replace('```', '').strip()

        # --- Extract plot configuration ---
        plot_config = extract_plot_configuration(cleaned_code, df)

        # --- Save JSON ---
        json_filename = save_plot_config_to_json(plot_config)

        # --- Display configuration in Streamlit ---
        display_plot_config(plot_config, json_filename)

        # --- Render using custom visualization tool ---
        result = viz_tool.render_plot(plot_config)

        return f"✅ Enhanced plot generated and saved to {json_filename}. {result}"

    except Exception as e:
        st.error(f"Error in enhanced plot wrapper: {e}")
        # Fallback to original matplotlib execution
        return original_plot_execution(cleaned_code, df)

def extract_plot_configuration(code: str, df: pd.DataFrame) -> Dict[str, Any]:
    """Extract comprehensive plot configuration from matplotlib/seaborn code."""

    config = {
        "plot_type": "bar",
        "x_data": [],
        "y_data": [],
        "title": "Chart",
        "xlabel": "X Axis",
        "ylabel": "Y Axis",
        "color": "#1f77b4",
        "figure_size": [12, 6],
        "styling": {"grid": True, "x_rotation": 0},
        "metadata": {
            "generated_at": datetime.now().isoformat(),
            "original_code": code,
            "dataframe_shape": df.shape,
            "dataframe_columns": df.columns.tolist()
        }
    }

    try:
        # --- Detect plot type ---
        config["plot_type"] = detect_plot_type(code)

        # --- Extract data safely ---
        plot_data = execute_with_data_extraction(code, df)
        config.update(plot_data)

        # --- Extract labels ---
        labels = extract_labels_from_code(code)
        config.update(labels)

        # --- Add fallback if x/y data missing ---
        if not config.get("x_data") or not config.get("y_data"):
            config = add_fallback_data(config, df)

    except Exception as e:
        st.warning(f"Plot configuration extraction failed: {e}")
        config = create_fallback_config(code, df)

    return config




def execute_with_data_extraction(code: str, df: pd.DataFrame) -> Dict[str, Any]:
    """Safely execute matplotlib/seaborn code and extract JSON."""
    extractor = PlotDataExtractor()

    # Minimal built-ins
    safe_builtins = {"range": range, "len": len, "min": min, "max": max, "sum": sum, "list": list}

    exec_globals = {"__builtins__": safe_builtins, "plt": extractor, "pd": pd, "df": df, "sns": extractor.sns}

    try:
        exec(code, exec_globals)
        return extractor.get_captured_data()
    except Exception as e:
        st.warning(f"Data extraction failed: {e}")
        return {"x_data": [], "y_data": []}
    finally:
        extractor.restore()

def add_fallback_data(config: Dict[str, Any], df: pd.DataFrame) -> Dict[str, Any]:
    """Add fallback data when extraction fails."""
    
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    if categorical_cols and numeric_cols:
        x_col = categorical_cols[0]
        y_col = numeric_cols[0]
        
        grouped = df.groupby(x_col)[y_col].sum().head(20)
        config["x_data"] = grouped.index.tolist()
        config["y_data"] = grouped.values.tolist()
        
        if config.get("xlabel") == "X Axis":
            config["xlabel"] = x_col.replace('_', ' ').title()
        if config.get("ylabel") == "Y Axis":
            config["ylabel"] = y_col.replace('_', ' ').title()
    
    return config

def create_fallback_config(code: str, df: pd.DataFrame) -> Dict[str, Any]:
    """Create fallback configuration when extraction completely fails."""
    
    return {
        "plot_type": "bar",
        "x_data": ["No Data"],
        "y_data": [0],
        "title": "Chart (Extraction Failed)",
        "xlabel": "X Axis",
        "ylabel": "Y Axis",
        "color": "#1f77b4",
        "figure_size": [10, 6],
        "styling": {"grid": True, "x_rotation": 0},
        "metadata": {
            "generated_at": datetime.now().isoformat(),
            "original_code": code,
            "extraction_status": "failed"
        }
    }

def display_plot_config(config: Dict[str, Any], filename: str):
    """Display plot configuration in Streamlit UI."""
    
    st.success(f"📊 Plot configuration extracted and saved to: `{filename}`")
    
    # Key metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Plot Type", config.get("plot_type", "Unknown"))
    with col2:
        st.metric("Data Points", len(config.get("x_data", [])))
    with col3:
        st.metric("Title", config.get("title", "Not Set"))
    
    # JSON view
    with st.expander("📄 View Complete JSON Configuration", expanded=False):
        st.json(config)
    
    # Download button
    json_str = json.dumps(config, indent=2, default=str)
    st.download_button(
        label="💾 Download JSON Config",
        data=json_str,
        file_name=filename,
        mime="application/json"
    )

def original_plot_execution(code: str, df: pd.DataFrame) -> str:
    """Execute original matplotlib code as fallback."""
    
    try:
        exec_globals = {"__builtins__": {}}
        exec_locals = {"df": df, "plt": plt, "pd": pd}
        
        exec(code, exec_globals, exec_locals)
        st.pyplot(plt.gcf())
        plt.clf()
        
        return "Matplotlib plot displayed successfully (fallback mode)."
        
    except Exception as e:
        return f"Plot execution error: {e}"

# =============================
# 4️⃣ Custom Tool Wrappers (Updated)
# =============================
def dataframe_tool_wrapper(expr: str) -> str:
    """
    Executes a pandas query on the DataFrame and forwards numerical
    or categorical results to the Calculator tool if needed.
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
        
    return str(result)

# =============================
# 5️⃣ Dynamic Agent Initialization (Updated)
# =============================
proxy_client = get_proxy_client("gen-ai-hub")
llm = ChatOpenAI(proxy_model_name="gpt-4o", proxy_client=proxy_client)

BASE_PROMPT = PromptTemplate.from_template("""
    You are a highly intelligent and helpful CSV data analysis agent with enhanced plotting capabilities.
    You have access to a pandas DataFrame named `df` with the following schema and data types:
    {schema}
    
    When users ask for plots, you can generate matplotlib code that will be automatically converted 
    to custom visualizations with JSON configuration extraction.
    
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
    Initializes and returns a conversational agent with enhanced plotting.
    """
    if 'df' not in st.session_state or st.session_state['df'] is None:
        return None

    df = st.session_state['df']
    schema = df.head(2).to_markdown()

    # Updated tools with enhanced plotting
    tools = [
        Tool(
            name="DataFrame-Query",
            func=dataframe_tool_wrapper,
            description=f"""
                Use this tool to query the CSV dataframe `df`.
                Schema: {schema}

                Rules:
                - If the query requires a calculation, return the raw data and let the Calculator tool handle the math.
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