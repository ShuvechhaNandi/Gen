import json
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

def json_plotter_func(json_data: str) -> str:
    """
    Parses a JSON string and generates a plot.
    
    Args:
        json_data: A JSON string containing plot data and configurations.
                   Expected format: {"plot_type": "bar" | "scatter",
                                    "x_data": [...],
                                    "y_data": [...],
                                    "title": "...",
                                    "xlabel": "...",
                                    "ylabel": "..."}
    Returns:
        A string indicating success or an error.
    """
    try:
        # Parse JSON
        plot_config = json.loads(json_data)
        
        # Extract required fields
        plot_type = plot_config.get("plot_type")
        x_data = plot_config.get("x_data")
        y_data = plot_config.get("y_data")
        title = plot_config.get("title", "Untitled Plot")
        xlabel = plot_config.get("xlabel", "X-Axis")
        ylabel = plot_config.get("ylabel", "Y-Axis")
        
        # Validate required fields
        if not plot_type:
            return "Error: Missing 'plot_type' in JSON input."
        if not x_data or not y_data:
            return "Error: Missing 'x_data' or 'y_data' in JSON input."
        
        # Validate data lengths match
        if len(x_data) != len(y_data):
            return f"Error: x_data length ({len(x_data)}) doesn't match y_data length ({len(y_data)})."
        
        # Validate plot type
        valid_plot_types = ["bar", "scatter"]
        if plot_type not in valid_plot_types:
            return f"Error: Unsupported plot type '{plot_type}'. Supported types: {valid_plot_types}"
        
        # Create the plot
        plt.figure(figsize=(10, 6))
        
        try:
            if plot_type == "bar":
                plt.bar(x_data, y_data, alpha=0.7, edgecolor='black', linewidth=0.5)
            elif plot_type == "scatter":
                plt.scatter(x_data, y_data, alpha=0.7, s=50)
            
            # Set labels and title
            plt.title(title, fontsize=14, fontweight='bold')
            plt.xlabel(xlabel, fontsize=12)
            plt.ylabel(ylabel, fontsize=12)
            
            # Improve readability
            plt.xticks(rotation=45, ha='right')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            # Display the plot in Streamlit
            st.pyplot(plt.gcf())
            
            # Clear the figure to prevent memory issues
            plt.close()
            
            return f"✅ {plot_type.title()} plot '{title}' generated successfully with {len(x_data)} data points."
            
        except Exception as plot_error:
            plt.close()  # Ensure cleanup on error
            return f"Error creating {plot_type} plot: {str(plot_error)}"
            
    except json.JSONDecodeError as json_error:
        return f"Error: Invalid JSON format - {str(json_error)}"
    except Exception as e:
        return f"Unexpected plotting error: {str(e)}"