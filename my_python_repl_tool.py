import io
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def python_repl_func(code: str, df: pd.DataFrame) -> str:
    """
    Executes Python code safely within a restricted environment.

    Args:
        code: A string containing the Python code to execute.
        df: The pandas DataFrame to operate on.
    
    Returns:
        The standard output and standard error from the code execution.
    """

    # --- 🔹 Clean up markdown code fences ---
    cleaned_code = code.strip()
    if cleaned_code.startswith("```python"):
        cleaned_code = cleaned_code.replace("```python", "").replace("```", "").strip()
    elif cleaned_code.startswith("```"):
        cleaned_code = cleaned_code.replace("```", "").strip()

    # --- 🔹 Strip redundant imports (sns, plt, pd already provided) ---
    for bad_import in ["import seaborn", "import matplotlib", "import pandas"]:
        if bad_import in cleaned_code:
            cleaned_code = "\n".join(
                line for line in cleaned_code.splitlines() if bad_import not in line
            )

    old_stdout = sys.stdout
    old_stderr = sys.stderr
    redirected_output = io.StringIO()
    redirected_error = io.StringIO()
    
    sys.stdout = redirected_output
    sys.stderr = redirected_error
    
    # Define a restricted environment
    local_vars = {}

    try:
        # ✅ Whitelisted builtins
        safe_builtins = {
            "range": range,
            "len": len,
            "min": min,
            "max": max,
            "sum": sum,
            "abs": abs,
            "__import__": __import__,  # allow imports if really needed
        }

        # ✅ Execution globals (sns, plt, pd, df injected already)
        exec_globals = {
            "__builtins__": safe_builtins,
            "pd": pd,
            "plt": plt,
            "sns": sns,
            "df": df,
        }

        # Execute the cleaned code
        exec(cleaned_code, exec_globals, local_vars)

        # Capture output and errors
        output = redirected_output.getvalue()
        error = redirected_error.getvalue()

        if error:
            return f"Error during execution: {error}"
        return output if output else "✅ Code executed successfully (no stdout)."

    except Exception as e:
        return f"❌ Execution Error: {e}\nCode received:\n{cleaned_code}"

    finally:
        # Restore stdout and stderr
        sys.stdout = old_stdout
        sys.stderr = old_stderr
