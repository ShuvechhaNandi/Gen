import ast, operator as op, math, statistics
import pandas as pd
from collections import Counter

# Supported operators
operators = {
    ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul,
    ast.Div: op.truediv, ast.Pow: op.pow, ast.USub: op.neg
}

# Allowed functions (safe)
allowed_funcs = {
    "sqrt": math.sqrt, "pow": math.pow, "abs": abs, "round": round,
    "sum": sum, "mean": statistics.mean, "median": statistics.median,
    "min": min, "max": max, "len": len,
    "stdev": statistics.stdev, "variance": statistics.variance,
    "mode": statistics.mode
}

def _eval_node(node):
    if isinstance(node, ast.Constant):
        return node.value
    elif isinstance(node, ast.List):
        return [_eval_node(elt) for elt in node.elts]
    elif isinstance(node, ast.BinOp):
        return operators[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    elif isinstance(node, ast.UnaryOp):
        return operators[type(node.op)](_eval_node(node.operand))
    elif isinstance(node, ast.Call):
        func_name = node.func.id
        if func_name not in allowed_funcs:
            raise ValueError(f"Function '{func_name}' not allowed")
        args = [_eval_node(arg) for arg in node.args]
        return allowed_funcs[func_name](*args)
    else:
        raise TypeError(f"Unsupported expression type: {type(node)}")

def safe_eval(expr):
    """Safely evaluate a string expression."""
    try:
        node = ast.parse(expr, mode="eval").body
        return _eval_node(node)
    except Exception as e:
        return f"Error: {e}"

def calculator_func(data, operation=None):
    """
    Universal Calculator Tool:
    - Accepts numeric list, categorical list, pandas Series, or single numbers.
    - Can perform sum, mean, median, min, max, len, stdev, variance, mode, value_counts.
    - If operation='none', automatically decides the correct aggregation.
    """

    # Convert pandas Series to list
    if isinstance(data, pd.Series):
        data = data.dropna().tolist()

    # Handle lists
    if isinstance(data, list):
        # Numeric list
        if all(isinstance(x, (int, float)) for x in data):
            if operation in (None, "none"):
                # Default: return the list itself
                return data
            opn = operation.lower()
            if opn == "sum":
                return sum(data)
            elif opn in ("mean", "average"):
                return statistics.mean(data)
            elif opn == "median":
                return statistics.median(data)
            elif opn == "min":
                return min(data)
            elif opn == "max":
                return max(data)
            elif opn in ("len", "count"):
                return len(data)
            elif opn == "stdev":
                return statistics.stdev(data)
            elif opn in ("var", "variance"):
                return statistics.variance(data)
            elif opn == "mode":
                return statistics.mode(data)
            else:  # custom safe eval
                try:
                    expr = f"{opn}({data})"
                    return safe_eval(expr)
                except Exception as e:
                    return f"Error in custom operation: {e}"

        # Categorical list
        else:
            if operation in (None, "none", "value_counts"):
                return dict(Counter(data))
            elif operation == "mode":
                return statistics.mode(data)
            elif operation in ("len", "count_unique"):
                return len(set(data))
            else:
                return f"Unsupported categorical operation: {operation}"

    # Handle single numbers
    elif isinstance(data, (int, float)):
        return data

    # Handle string expressions directly
    elif isinstance(data, str):
        return safe_eval(data)

    else:
        return f"Unsupported input type: {type(data)}"
