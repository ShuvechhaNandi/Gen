import pandas as pd
import matplotlib.pyplot as plt
from langchain_experimental.tools.python.tool import PythonREPLTool
import streamlit as st

# ---------- Core function (usable by LangChain agent) ----------
def python_repl_func(code: str, df: pd.DataFrame = None) -> str:
    """
    Execute Python code in a safe REPL environment with access to:
    - df : the pandas DataFrame
    - pd : pandas module

    Displays matplotlib figures in Streamlit if generated.
    Returns the string output or errors.
    """
    if df is None:
        return "❌ No dataframe available"
    if not code.strip():
        return "❌ No code provided."

    try:
        # Initialize Python REPL with DataFrame and pandas available
        python_repl = PythonREPLTool(locals={"df": df, "pd": pd})

        # Execute the code
        result = python_repl.run(code)

        # If a matplotlib figure was created, display it in Streamlit
        fig = plt.gcf()
        if len(fig.axes) > 0:
            st.pyplot(fig)
            plt.clf()  # Clear figure for next plot

        return result

    except Exception as e:
        return f"⚠️ Error executing Python code: {e}"
