"""
custom_visualization_tool.py
============================
Custom visualization tool that renders plots from JSON specifications.
This module can be imported and used in any Streamlit application.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
from typing import Dict, List, Any, Optional


class CustomVisualizationTool:
    """Custom visualization tool that renders from JSON specifications."""
    
    def __init__(self):
        self.plot_functions = {
            "bar": self.create_bar_plot,
            "line": self.create_line_plot,
            "scatter": self.create_scatter_plot,
            "stacked_bar_line_combo": self.create_complex_combo_plot,
            "pie": self.create_pie_plot,
            "histogram": self.create_histogram_plot,
            "multi_line": self.create_multi_line_plot,
            "stacked_bar": self.create_stacked_bar_plot
        }
    
    def render_plot(self, json_data: str) -> str:
        """
        Main function to render plot from JSON data.
        
        Args:
            json_data: JSON string or dict containing plot configuration
            
        Returns:
            str: Success or error message
        """
        try:
            if isinstance(json_data, str):
                plot_config = json.loads(json_data)
            else:
                plot_config = json_data
            
            plot_type = plot_config.get("plot_type")
            print("plot type: ",plot_type)
            
            if plot_type not in self.plot_functions:
                return f"Unsupported plot type: {plot_type}. Supported types: {list(self.plot_functions.keys())}"
            
            # Call the appropriate plotting function
            self.plot_functions[plot_type](plot_config)
            return f"Successfully created {plot_type} plot"
            
        except json.JSONDecodeError as e:
            return f"Invalid JSON format: {e}"
        except Exception as e:
            return f"Error rendering plot: {e}"
    
    def create_bar_plot(self, config: Dict) -> None:
        """Create simple bar plot."""
        fig, ax = plt.subplots(figsize=config.get("figure_size", [10, 6]))
        
        x_data = config.get("x_data", [])
        y_data = config.get("y_data", [])
        
        if not x_data or not y_data:
            ax.text(0.5, 0.5, 'No data to display', ha='center', va='center', transform=ax.transAxes)
        else:
            ax.bar(x_data, y_data, color=config.get("color", "#1f77b4"))
        
        self.apply_basic_styling(ax, config)
        st.pyplot(plt.gcf())
        plt.clf()
    
    def create_line_plot(self, config: Dict) -> None:
        """Create simple line plot."""
        fig, ax = plt.subplots(figsize=config.get("figure_size", [10, 6]))
        
        x_data = config.get("x_data", [])
        y_data = config.get("y_data", [])
        
        if not x_data or not y_data:
            ax.text(0.5, 0.5, 'No data to display', ha='center', va='center', transform=ax.transAxes)
        else:
            ax.plot(x_data, y_data,
                    color=config.get("color", "#1f77b4"),
                    marker=config.get("marker", "o"),
                    linewidth=config.get("linewidth", 1))
        
        self.apply_basic_styling(ax, config)
        st.pyplot(plt.gcf())
        plt.clf()
    
    def create_scatter_plot(self, config: Dict) -> None:
        """Create scatter plot."""
        fig, ax = plt.subplots(figsize=config.get("figure_size", [10, 6]))
        
        x_data = config.get("x_data", [])
        y_data = config.get("y_data", [])
        
        if not x_data or not y_data:
            ax.text(0.5, 0.5, 'No data to display', ha='center', va='center', transform=ax.transAxes)
        else:
            ax.scatter(x_data, y_data,
                       color=config.get("color", "#1f77b4"),
                       alpha=config.get("alpha", 0.7))
        
        self.apply_basic_styling(ax, config)
        st.pyplot(plt.gcf())
        plt.clf()
    
    def create_multi_line_plot(self, config: Dict) -> None:
        """Create multi-line plot."""
        fig, ax = plt.subplots(figsize=config.get("figure_size", [10, 6]))
        
        x_data = config.get("x_data", [])
        data_series = config.get("data_series", [])
        
        if not x_data or not data_series:
            ax.text(0.5, 0.5, 'No data to display', ha='center', va='center', transform=ax.transAxes)
        else:
            for series in data_series:
                ax.plot(x_data, series.get("data", []),
                       label=series.get("name", "Series"),
                       color=series.get("color", "#1f77b4"),
                       marker=series.get("marker", "o"))
        
        self.apply_basic_styling(ax, config)
        ax.legend()
        st.pyplot(plt.gcf())
        plt.clf()
    
    def create_stacked_bar_plot(self, config: Dict) -> None:
        """Create stacked bar plot."""
        fig, ax = plt.subplots(figsize=config.get("figure_size", [10, 6]))
        
        x_data = config.get("x_data", [])
        data_series = config.get("data_series", [])
        
        if not x_data or not data_series:
            ax.text(0.5, 0.5, 'No data to display', ha='center', va='center', transform=ax.transAxes)
            st.pyplot(plt.gcf())
            plt.clf()
            return
        
        # Create stacked bars
        bottom_values = np.zeros(len(x_data))
        
        for series in data_series:
            data = series.get("data", [])
            if len(data) == len(x_data):
                ax.bar(x_data, data,
                       bottom=bottom_values,
                       label=series.get("name", "Series"),
                       color=series.get("color", "#1f77b4"))
                bottom_values += np.array(data)
        
        self.apply_basic_styling(ax, config)
        ax.legend()
        st.pyplot(plt.gcf())
        plt.clf()
    
    def create_complex_combo_plot(self, config: Dict) -> None:
        """Create complex combo plot (stacked bar + line)."""
        styling = config.get("styling", {})
        fig, ax = plt.subplots(figsize=styling.get("figure_size", [12, 8]))
        
        x_data = config.get("x_data", [])
        data_series = config.get("data_series", [])
        
        if not x_data or not data_series:
            ax.text(0.5, 0.5, 'No data to display', ha='center', va='center', transform=ax.transAxes)
            st.pyplot(plt.gcf())
            plt.clf()
            return
        
        # Process stacked bars
        stack_bottoms = {}
        
        for series in data_series:
            if series.get("type") == "bar":
                stack_group = series.get("stack_group", "default")
                
                if stack_group not in stack_bottoms:
                    stack_bottoms[stack_group] = np.zeros(len(x_data))
                
                data = series.get("data", [])
                if len(data) == len(x_data):
                    bars = ax.bar(x_data, data,
                                bottom=stack_bottoms[stack_group],
                                label=series["name"],
                                color=series.get("color", "#1f77b4"))
                    
                    # Add data labels if requested
                    if series.get("show_labels", False):
                        for i, (bar, value) in enumerate(zip(bars, data)):
                            if value > 0:
                                height = stack_bottoms[stack_group][i] + value / 2
                                ax.text(i, height, str(value), 
                                      ha='center', va='center', 
                                      color='black', fontsize=10)
                    
                    stack_bottoms[stack_group] += np.array(data)
        
        # Process line plots
        for series in data_series:
            if series.get("type") == "line":
                data = series.get("data", [])
                if len(data) == len(x_data):
                    ax.plot(x_data, data,
                           label=series["name"],
                           color=series.get("color", "#ff7f0e"),
                           marker=series.get("marker", "o"),
                           linewidth=series.get("linewidth", 2))
                    
                    # Add data labels if requested
                    if series.get("show_labels", False):
                        for i, value in enumerate(data):
                            if value > 0:
                                ax.text(i, value + 50, str(value),
                                      ha='center', va='bottom',
                                      color=series["color"], fontsize=10)
        
        self.apply_advanced_styling(ax, config)
        st.pyplot(plt.gcf())
        plt.clf()
    
    def create_pie_plot(self, config: Dict) -> None:
        """Create pie chart."""
        fig, ax = plt.subplots(figsize=config.get("figure_size", [8, 8]))
        
        x_data = config.get("x_data", [])
        y_data = config.get("y_data", [])
        
        if not x_data or not y_data:
            ax.text(0.5, 0.5, 'No data to display', ha='center', va='center', transform=ax.transAxes)
        else:
            ax.pie(y_data, labels=x_data, autopct='%1.1f%%', startangle=90)
        
        ax.set_title(config.get("title", "Pie Chart"))
        st.pyplot(plt.gcf())
        plt.clf()
    
    def create_histogram_plot(self, config: Dict) -> None:
        """Create histogram."""
        fig, ax = plt.subplots(figsize=config.get("figure_size", [10, 6]))
        
        data = config.get("x_data", [])
        
        if not data:
            ax.text(0.5, 0.5, 'No data to display', ha='center', va='center', transform=ax.transAxes)
        else:
            ax.hist(data, bins=config.get("bins", 20),
                    color=config.get("color", "#1f77b4"), alpha=0.7)
        
        self.apply_basic_styling(ax, config)
        st.pyplot(plt.gcf())
        plt.clf()
    
    def apply_basic_styling(self, ax, config: Dict) -> None:
        """Apply basic styling to plots."""
        ax.set_title(config.get("title", "Chart"), fontsize=16, fontweight='bold')
        ax.set_xlabel(config.get("xlabel", "X Axis"), fontsize=12)
        ax.set_ylabel(config.get("ylabel", "Y Axis"), fontsize=12)
        
        styling = config.get("styling", {})
        
        if styling.get("grid", True):
            ax.grid(True, linestyle='--', alpha=0.5)
        
        if "x_rotation" in styling:
            plt.xticks(rotation=styling["x_rotation"])
    
    def apply_advanced_styling(self, ax, config: Dict) -> None:
        """Apply advanced styling for complex plots."""
        self.apply_basic_styling(ax, config)
        
        styling = config.get("styling", {})
        
        if "y_limit" in styling:
            ax.set_ylim(styling["y_limit"])
        
        if "legend_position" in styling:
            ax.legend(loc=styling["legend_position"])
        
        if styling.get("x_rotation"):
            ax.set_xticklabels(config["x_data"], 
                             rotation=styling["x_rotation"], 
                             ha="right")
