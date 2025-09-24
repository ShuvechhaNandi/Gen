# Reads secrets (API keys, SAP AI Core configs, etc.) from .env file.
# Ensures your app has access to credentials without hardcoding them.

from dotenv import load_dotenv
load_dotenv(dotenv_path=".env") 

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os
from langchain.agents import initialize_agent, Tool
from langchain_experimental.tools.python.tool import PythonREPLTool
from gen_ai_hub.proxy.langchain.openai import ChatOpenAI
from gen_ai_hub.proxy.core.proxy_clients import get_proxy_client

# Creates a connection (proxy client) to SAP’s Generative AI Hub.

# Think of it like plugging your laptop into the internet before 
# you can browse — without this, your app can’t talk to SAP AI Core.
proxy_client = get_proxy_client('gen-ai-hub')

# '''Wraps the actual LLM model you want to use (here gpt-4o) in a way that LangChain understands.

# You’re basically telling LangChain:

# “Use the model named gpt-4o.”
# And connect to it through the proxy client I just set up.'''

# '''This code logs into SAP AI Core’s model hub and says:
# 👉 “Hey, I want to use the gpt-4o model for chat, and I’ll talk to it through the SAP proxy client.”

# So now, when your agent sends a query, it actually goes to SAP AI Core → gpt-4o → gets the response → comes back into your app.'''
llm = ChatOpenAI(proxy_model_name='gpt-4o', proxy_client=proxy_client)

st.set_page_config(page_title="CSV Agent (SAP AI Core)", layout="wide")
st.title("🤖 CSV Agent — Query any CSV with SAP AI Core LLM")

# '''
# First line: “User, please upload your CSV file so I can analyze it.”

# Second line: “Which SAP AI Core model do you want me to use? (Default: gpt-4o)”

# Third line: “Which client connection should I use? (Default: OpenAI, but you can change if needed).”'''
uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
model_name = st.text_input("Model name (SAP AI Core model, e.g. 'gpt-4o')", value="gpt-4o")
client_choice = st.text_input("Client name (optional, e.g. OpenAI or GenerativeModel)", value="OpenAI")

# Helper to show an example CSV if user wants
if st.button("Show example CSV"):
    example = pd.DataFrame({
        "Country": ["India","China","Pakistan","Bangladesh"],
        "Cows": [300,250,180,120]
    })
    st.dataframe(example)
    st.download_button("Download example CSV", example.to_csv(index=False), file_name="cattle_asia.csv")

if uploaded_file is None:
    st.info("Upload a CSV and then type a natural-language query (e.g. 'Plot a bar graph of cows across countries').")
    st.stop()

# Read dataset
df = pd.read_csv(uploaded_file)
st.write("### Data preview")
st.dataframe(df.head())

# '''It’s a wrapper around your function dataframe_tool(expr: str).

# This lets the agent evaluate simple pandas expressions on the uploaded DataFrame (df).

# Example:

# You ask: “What’s the total number of cows?”

# The LLM converts your question into an expression:

# df['Cows'].sum()
# The tool runs it and returns 850.

# Safety: You restricted it so it only knows about df and pd. (So it can’t access your whole system).'''

# Define a safe-ish DataFrame tool (not 100% secure — see notes below)
def dataframe_tool(expr: str):
    # """
    # Evaluate simple expressions referencing `df` and common pandas ops.
    # Allowed objects: df, pd
    # Example input: df.groupby('Country')['Cows'].sum()
    # """
    allowed_globals = {"pd": pd}
    allowed_locals = {"df": df}
    try:
        # WARNING: eval can be dangerous if you run untrusted code.
        result = eval(expr, {"__builtins__": {}}, {**allowed_globals, **allowed_locals})
        # If result is a DataFrame/Series, return a small preview string
        if isinstance(result, (pd.DataFrame, pd.Series)):
            return result.head().to_string()
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"


# This tool runs raw Python code in a REPL (like a mini Python console).

# It’s especially useful for plotting or doing custom logic.

# Example:

# You ask: “Plot a bar chart of cows across countries.”

# The LLM writes Python code using matplotlib:

# import matplotlib.pyplot as plt
# df.plot(kind="bar", x="Country", y="Cows")
# plt.show()


# The PythonREPL executes it → generates the plot → Streamlit shows it.

# Python REPL tool (code execution), useful for plots.
python_repl = PythonREPLTool()

tools = [
    Tool(name="DataFrameTool", func=dataframe_tool, description="Run pandas expressions on the dataframe `df`. Example: df['Cows'].sum()"),
    Tool(name="PythonREPL", func=python_repl.run, description="Executes Python code (has access to variables you pass). Use for plotting (matplotlib).")
]
# '''⚙️ How the agent uses them together

# You give a natural-language query:
# “Plot a bar graph of cows across countries.”

# The LLM (via LangChain) decides:

# “I need to use PythonREPL, because this is about plotting.”

# It writes the code → runs it → result comes back.

# Streamlit shows the output (numbers or plots).'''
# '''DataFrameTool = “Ask me for numbers/tables from the CSV.”

# PythonREPL = “Ask me for visualizations or code execution.”

# The agent is the “brain” that picks which tool to use depending on your question.'''

# Build agent
agent = initialize_agent(tools, llm, agent="zero-shot-react-description", verbose=False)

# Query box
query = st.text_area("Ask a question about your dataset", height=120, value="Plot a bar graph using pandas visualising the availability of cows across all countries.")

if st.button("Run Query"):
    with st.spinner("Running agent..."):
        try:
            # Run the agent with the user's prompt
            result = agent.run(query)
            st.write("### Agent output (text)")
            st.write(result)
            # If the agent or PythonREPL created a plot in current session, show it.
            # We attempt to show the current matplotlib figure if any.
            fig = plt.gcf()
            # If there's content on the figure axes, display it
            if len(fig.axes) > 0:
                st.write("### Plot")
                st.pyplot(fig)
                plt.clf()
        except Exception as e:
            st.error(f"Agent error: {e}")
