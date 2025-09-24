# =========================================================
# Hardened DataFrame Tool (Never crashes, safe fallbacks)
# =========================================================
import pandas as pd
import json

def dataframe_tool(expr: str, df: pd.DataFrame) -> dict:
    """
    Safely evaluates a pandas expression on a DataFrame.
    - Cleans stray formatting (backticks, spaces)
    - Always returns structured JSON output
    - Never throws unhandled errors
    """

    if df is None:
        return {"action": "error", "output": "No CSV uploaded."}

    # Clean expression from accidental backticks/whitespace
    expr = expr.strip().strip("`")

    # Restrict globals and locals for security
    allowed_globals = {"pd": pd}
    allowed_locals = {"df": df}

    try:
        # Evaluate safely
        result = eval(expr, {"__builtins__": {}}, {**allowed_globals, **allowed_locals})

        # --- Handle Series (always return dict form) ---
        if isinstance(result, pd.Series):
            return {
                "action": "result",
                "output": json.dumps(result.dropna().to_dict()),
                "message": "Returning pandas Series as dict (label:value)."
            }

        # --- Handle DataFrame ---
        elif isinstance(result, pd.DataFrame):
            return {
                "action": "result",
                "output": result.to_markdown(),
                "message": "Returning DataFrame as markdown table."
            }

        # --- Handle single numeric values ---
        elif isinstance(result, (int, float)):
            return {
                "action": "Calculator",
                "operation": "none",
                "raw_values": [result],
                "message": "Forwarding single numeric result to Calculator."
            }

        # --- Handle lists or other iterables ---
        elif isinstance(result, (list, tuple)):
            return {
                "action": "result",
                "output": json.dumps(result),
                "message": "Returning list/tuple as JSON array."
            }

        # --- Handle generic Python objects ---
        else:
            return {
                "action": "result",
                "output": str(result),
                "message": f"Returning {type(result).__name__} as string."
            }

    except Exception as e:
        # Safe fallback if eval fails
        return {
            "action": "error",
            "output": f"Could not evaluate expression safely: {expr}",
            "message": str(e)
        }
