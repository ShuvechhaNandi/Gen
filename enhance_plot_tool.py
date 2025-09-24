from datetime import datetime
import re
import json
import textwrap
import seaborn as sns
from typing import Dict, Any, List, Optional

from matplotlib import pyplot as plt
import pandas as pd
from Visualization import CustomVisualizationTool
import streamlit as st

# Initialize custom visualization tool
viz_tool = CustomVisualizationTool()


# =============================
# Enhanced Plot Tool Classes
# =============================
class PlotDataExtractor:
    """Mock matplotlib.pyplot that captures plot data instead of rendering."""
    # Constructor method that initializes a new instance of the PlotDataExtractor class
    def __init__(self):
        # Creates an empty dictionary to store the main plot data (x_data, y_data, colors, etc.)
        self.captured_data = {}
        # Creates an empty list to track all plotting function calls in order (useful for multi-plot scenarios)
        self.plot_calls = []
        # Defines a list of default matplotlib colors in hex format:
        #1f77b4 = Blue
        #ff7f0e = Orange
        #2ca02c = Green
        #d62728 = Red
        self.colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
        # Initializes a counter to track which color to use next for automatic color cycling
        self.color_index = 0
    # Method to handle bar chart plotting calls

    # x: X-axis data (categories/labels)
    # height: Y-axis data (bar heights/values)
    # **kwargs: Additional keyword arguments (color, width, alpha, etc.)
    def bar(self, x, height, **kwargs):
        # Start creating a dictionary to store all bar chart configuration
        data = {
            # Store x-axis data after converting it to JSON-serializable format (handles NumPy arrays, pandas data, etc.)
            "x_data": self._convert_to_serializable(x),
            # Store y-axis data (bar heights) after converting to JSON-serializable format
            "y_data": self._convert_to_serializable(height),
            # Get the color from keyword arguments, defaulting to blue (#1f77b4) if not specified
            "color": kwargs.get("color", "#1f77b4"),
            # Get bar width from keyword arguments, defaulting to 0.8 (matplotlib standard)
            "width": kwargs.get("width", 0.8),
            # Get transparency level from keyword arguments, defaulting to 1.0 (fully opaque)
            "alpha": kwargs.get("alpha", 1.0)
        }
        # Merge the new bar chart data into the main captured_data dictionary
        self.captured_data.update(data)
        # Add this bar chart call to the list of all plot calls as a tuple containing plot type and data
        self.plot_calls.append(("bar", data))
        return self
    # Method to handle line plot calls

    # *args: Variable number of positional arguments (could be just y-data, or x and y data)
    # **kwargs: Keyword arguments for styling
    def plot(self, *args, **kwargs):
        # Check if both x and y data were provided (2 or more arguments)
        # If 2+ args, first argument is x-data - convert to serializable format
        # If 2+ args, second argument is y-data - convert to serializable format
        # Check if only one argument was provided (just y-data)
        # If 1 arg, it's the y-data - convert to serializable format
        # Generate sequential x-values (0, 1, 2, ...) based on length of y-data
        # Handle case where no arguments were provided
        # Set both x and y data to empty lists if no arguments given
        if len(args) >= 2:
            x_data = self._convert_to_serializable(args[0])
            y_data = self._convert_to_serializable(args[1])
        elif len(args) == 1:
            y_data = self._convert_to_serializable(args[0])
            x_data = list(range(len(y_data)))
        else:
            x_data = y_data = []
        
        data = {
            "x_data": x_data,
            "y_data": y_data,
            # Get color from kwargs, or use next color in the default palette (using modulo for cycling)
            "color": kwargs.get("color", self.colors[self.color_index % len(self.colors)]),
            # Get marker style from kwargs, defaulting to circle ("o")
            "marker": kwargs.get("marker", "o"),
            # Get line width from kwargs, defaulting to 1
            "linewidth": kwargs.get("linewidth", 1),
            # Get legend label from kwargs, or auto-generate based on number of existing plot calls
            "label": kwargs.get("label", f"Series {len(self.plot_calls) + 1}")
        }
        # Merge the new linr chart data into the main captured_data dictionary
        self.captured_data.update(data)
        # Add this line chart call to the list of all plot calls as a tuple containing plot type and data
        self.plot_calls.append(("plot", data))
        # Increment color index so next plot gets a different color
        self.color_index += 1
        return self
    
    def scatter(self, x, y, **kwargs):
        data = {
            "x_data": self._convert_to_serializable(x),
            "y_data": self._convert_to_serializable(y),
            "color": kwargs.get("color", "#ff7f0e"),
            "alpha": kwargs.get("alpha", 0.7),
            "s": kwargs.get("s", 20)
        }
        self.captured_data.update(data)
        self.plot_calls.append(("scatter", data))
        return self
    
    def pie(self, x, **kwargs):
        """
        Custom pie extractor:
        - x: the first positional argument → treated as y_data (sizes)
        - labels: keyword argument → treated as x_data
        - All other kwargs are ignored for extraction purposes
        """
        y_data = self._convert_to_serializable(x)
        x_data = self._convert_to_serializable(kwargs.get(
            "labels", [f"Category {i+1}" for i in range(len(y_data))]
        ))

        data = {
            "y_data": y_data,
            "x_data": x_data
        }

        self.captured_data.update(data)
        self.plot_calls.append(("pie", data))
        return self

    # def pie(self, x, **kwargs):
    #     data = {
    #         # Store pie slice values as y_data (pie charts use values, not traditional x/y coordinates)
    #         "y_data": self._convert_to_serializable(x),
    #         # Looks for "labels" in kwargs
    #         # If not found, auto-generates labels like "Category 1", "Category 2", etc.
    #         # Uses list comprehension to create labels for each data point
    #         # Stores as x_data (representing category names)
    #         "x_data": kwargs.get("labels", [f"Category {i+1}" for i in range(len(self._convert_to_serializable(x)))]),
    #     }
    #     self.captured_data.update(data)
    #     self.plot_calls.append(("pie", data))
    #     return self
    
    def hist(self, x, **kwargs):
        data = {
            "x_data": self._convert_to_serializable(x),
            "bins": kwargs.get("bins", 10),
            "color": kwargs.get("color", "#1f77b4"),
            "alpha": kwargs.get("alpha", 0.7)
        }
        self.captured_data.update(data)
        self.plot_calls.append(("hist", data))
        return self
    
    # Mock methods
    def xlabel(self, label): pass
    def ylabel(self, label): pass  
    def title(self, title): pass
    def legend(self): pass
    def grid(self, *args, **kwargs): pass
    def xticks(self, *args, **kwargs): pass
    def yticks(self, *args, **kwargs): pass
    def show(self): pass
    def clf(self): pass
    def figure(self, *args, **kwargs): return self
    def gcf(self): return self
    
    # Internal helper to store calls
    def _save_call(self, plot_type, data):
        self.captured_data.update(data)
        self.plot_calls.append((plot_type, data))
    def _convert_to_serializable(self, data):
        """Convert data to JSON-serializable format."""
        #  Check if data has a tolist() method (NumPy arrays, pandas Series have this)

        if hasattr(data, 'tolist'):
            # Convert NumPy array or pandas Series to Python list
            return data.tolist()
            # Check if data is already a list or tuple
        elif isinstance(data, (list, tuple)):
            # Use list comprehension to convert each item in the list/tuple individually
            return [self._convert_item(item) for item in data]
        else:
            # Convert single item using the item conversion method
            return self._convert_item(data)
    
    def _convert_item(self, item):
        """Convert individual item to JSON-serializable format."""
        # Check if item is a pandas NaN (Not a Number) value,Convert NaN to None (JSON-serializable null)
        if pd.isna(item):
            return None
        # Check if item has .item() method (NumPy scalars have this),Convert NumPy scalar to Python native type
        elif hasattr(item, 'item'):
            return item.item()
        # Check if item is a pandas Timestamp or Python datetime object,Convert datetime to ISO format string (e.g., "2023-12-01T10:30:00")
        elif isinstance(item, (pd.Timestamp, datetime)):
            return item.isoformat()
        else:
            return item
#     get_captured_data() called
#          ↓
#     Check conditions:
#     - Multiple plot calls?
#     - All calls are "plot" type?
#          ↓
#     ┌─── YES ────┐         ┌─── NO ────┐
#     ↓            ↓         ↓           ↓
# Multi-line    Create     Single     Return
# detected    data_series   plot    captured_data
#     ↓         structure     ↓           ↓
# Return special    ↓       Return    Simple data
# multi-series  ←──┘       simple    structure
# structure                data
    def get_captured_data(self):
        """Return captured data appropriate for the plot type."""
        if not self.plot_calls:
            return {"x_data": [], "y_data": []}

        # For multi-line plots, return data_series
        if len(self.plot_calls) > 1 and all(pt[0] == "line" for pt in self.plot_calls):
            return {
                "x_data": self.plot_calls[0][1]["x_data"],
                "data_series": [
                    {
                        "name": call[1].get("label", f"Series {i+1}"),
                        "data": call[1]["y_data"],
                        "color": call[1].get("color", self.colors[i % len(self.colors)]),
                        "marker": call[1].get("marker", "o")
                    }
                    for i, call in enumerate(self.plot_calls)
                ]
            }
        # For other single plots, return last captured call
        return self.plot_calls[-1][1]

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
def clean_agent_code(code: str) -> str:
    """
    Clean agent-generated code for safe exec.
    - Remove triple backticks and language hints
    - Dedent code to remove uniform leading spaces
    - Strip leading/trailing whitespace
    """
    # Remove starting ```python or ```any
    code = re.sub(r"^```(\w+)?", "", code, flags=re.MULTILINE)
    # Remove ending ```
    code = code.replace("```", "")
    # Dedent to fix indentation issues
    code = textwrap.dedent(code)
    # Strip leading/trailing newlines and spaces
    code = code.strip()
    return code


def enhanced_plot_tool_wrapper(code: str) -> str:
    """
    Enhanced plot wrapper that extracts JSON and offers custom visualization.
    """
    if 'df' not in st.session_state or st.session_state['df'] is None:
        return "Error: No CSV file has been uploaded yet."

    df = st.session_state['df']
    
    try:
        
        cleaned_code = clean_agent_code(code)
        print(f"DEBUG: Original code: {repr(code)}")
        print(f"DEBUG: Cleaned code: {repr(cleaned_code)}")
        
        # Extract plot configuration
        plot_config = extract_plot_configuration(cleaned_code, df)
        
        # Save to JSON file
        json_filename = save_plot_config_to_json(plot_config)
        
        # Display configuration
        display_plot_config(plot_config, json_filename)
        
        # Render with custom visualization tool
        result = viz_tool.render_plot(plot_config)
        
        return f"✅ Enhanced plot generated and saved to {json_filename}. {result}"
        
    except Exception as e:
        st.error(f"Error in enhanced plot wrapper: {e}")
        # Fallback to original matplotlib
        return original_plot_execution(cleaned_code, df)

def extract_plot_configuration(code: str, df: pd.DataFrame) -> Dict[str, Any]:
    """Extract comprehensive plot configuration from matplotlib code."""
    
    # Initialize configuration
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
        # Detect plot type
        config["plot_type"] = detect_plot_type(code)
        
        # Extract data using mock pyplot
        plot_data = execute_with_data_extraction(code, df)
        config.update(plot_data)
        
        # Extract labels from code
        labels = extract_labels_from_code(code)
        config.update(labels)
        print("let's print config: ",config)
        # Add intelligent defaults if missing data
        if not config.get("x_data") or not config.get("y_data"):
            config = add_fallback_data(config, df)
        
    except Exception as e:
        st.warning(f"Plot configuration extraction failed: {e}")
        config = create_fallback_config(code, df)
    
    return config

def execute_with_data_extraction(code: str, df: pd.DataFrame) -> Dict[str, Any]:
    """Execute matplotlib code with data extraction."""
    
    extractor = PlotDataExtractor()
    # ✅ Whitelisted builtins
    safe_builtins = {
            "enumerate": enumerate,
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
            "plt": extractor,
            "sns": sns,
            "df": df,
        }
    
    try:
        exec(code, exec_globals)
        return extractor.get_captured_data()
    except Exception as e:
        st.warning(f"Data extraction failed: {e}")
        return {"x_data": [], "y_data": []}

def add_fallback_data(config: Dict[str, Any], df: pd.DataFrame) -> Dict[str, Any]:
    """Add fallback data when extraction fails."""
    print("Add fallback data when extraction fails. Let's do it.")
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
        print("original_plot executed!!!")
        exec_globals = {"__builtins__": {}}
        exec_locals = {"df": df, "plt": plt, "pd": pd}
        
        exec(code, exec_globals, exec_locals)
        print("execute original matplotlib code!!!")
        st.pyplot(plt.gcf())
        plt.clf()
        
        return "Matplotlib plot displayed successfully (fallback mode)."
        
    except Exception as e:
        return f"Plot execution error: {e}"