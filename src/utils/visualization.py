import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
from typing import Dict, List, Any
import pandas as pd
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


class MetricsVisualizer:
    """
    Visualization tools for optimization metrics.
    Supports both static (matplotlib) and interactive (plotly) visualizations.
    """

    def __init__(self, dark_mode: bool = False):
        self.dark_mode = dark_mode
        self._setup_styling()

    def _setup_styling(self):
        """Setup visualization styling"""
        if self.dark_mode:
            plt.style.use('dark_background')
            self.colors = {
                'primary': '#2ecc71',
                'secondary': '#3498db',
                'warning': '#f1c40f',
                'error': '#e74c3c',
                'background': '#2c3e50'
            }
        else:
            plt.style.use('seaborn')
            self.colors = {
                'primary': '#27ae60',
                'secondary': '#2980b9',
                'warning': '#f39c12',
                'error': '#c0392b',
                'background': '#ecf0f1'
            }

    def create_performance_dashboard(
            self,
            metrics: Dict[str, Any],
            save_path: str = "performance_dashboard.html"
    ):
        """
        Create an interactive performance dashboard using Plotly.

        Args:
            metrics: Dictionary containing optimization metrics
            save_path: Path to save the dashboard HTML
        """
        try:
            # Create subplots
            fig = make_subplots(
                rows=3, cols=2,
                subplot_titles=(
                    'Performance Over Time',
                    'Memory Usage',
                    'Cache Effectiveness',
                    'Batch Processing',
                    'Operation Statistics',
                    'Optimization Score'
                )
            )

            # Add performance trend
            self._add_performance_trend(fig, metrics, row=1, col=1)

            # Add memory usage
            self._add_memory_usage(fig, metrics, row=1, col=2)

            # Add cache effectiveness
            self._add_cache_metrics(fig, metrics, row=2, col=1)

            # Add batch processing
            self._add_batch_metrics(fig, metrics, row=2, col=2)

            # Add operation stats
            self._add_operation_stats(fig, metrics, row=3, col=1)

            # Add optimization score
            self._add_optimization_score(fig, metrics, row=3, col=2)

            # Update layout
            fig.update_layout(
                height=1200,
                showlegend=True,
                title_text="Optimization Performance Dashboard",
                template='plotly_dark' if self.dark_mode else 'plotly_white'
            )

            # Save dashboard
            fig.write_html(save_path)
            logger.info(f"Dashboard saved to {save_path}")

        except Exception as e:
            logger.error(f"Error creating dashboard: {e}")

    def _add_performance_trend(self, fig, metrics: Dict[str, Any], row: int, col: int):
        """Add performance trend visualization"""
        if 'performance_trends' in metrics:
            trends = metrics['performance_trends']
            operations = list(trends.keys())
            trend_values = [t['trend_coefficient'] for t in trends.values()]

            fig.add_trace(
                go.Bar(
                    x=operations,
                    y=trend_values,
                    name='Performance Trend',
                    marker_color=[
                        self.colors['primary'] if v >= 0 else self.colors['error']
                        for v in trend_values
                    ]
                ),
                row=row, col=col
            )

    def _add_memory_usage(self, fig, metrics: Dict[str, Any], row: int, col: int):
        """Add memory usage visualization"""
        if 'memory_usage' in metrics:
            memory_data = metrics['memory_usage']

            fig.add_trace(
                go.Scatter(
                    x=list(range(len(memory_data['average']))),
                    y=memory_data['average'],
                    name='Memory Usage',
                    fill='tozeroy',
                    line=dict(color=self.colors['secondary'])
                ),
                row=row, col=col
            )

    def _add_cache_metrics(self, fig, metrics: Dict[str, Any], row: int, col: int):
        """Add cache effectiveness visualization"""
        if 'cache_effectiveness' in metrics:
            cache_data = metrics['cache_effectiveness']

            fig.add_trace(
                go.Pie(
                    labels=['Hits', 'Misses'],
                    values=[cache_data['hits'], cache_data['misses']],
                    name='Cache Effectiveness',
                    marker_colors=[self.colors['primary'], self.colors['error']]
                ),
                row=row, col=col
            )

    def _add_batch_metrics(self, fig, metrics: Dict[str, Any], row: int, col: int):
        """Add batch processing visualization"""
        if 'batch_processing' in metrics:
            batch_data = metrics['batch_processing']

            fig.add_trace(
                go.Scatter(
                    x=list(range(len(batch_data['average_size']))),
                    y=batch_data['average_size'],
                    name='Batch Size',
                    mode='lines+markers',
                    line=dict(color=self.colors['primary'])
                ),
                row=row, col=col
            )

    def _add_operation_stats(self, fig, metrics: Dict[str, Any], row: int, col: int):
        """Add operation statistics visualization"""
        if 'operation_stats' in metrics:
            stats = metrics['operation_stats']
            operations = list(stats.keys())
            durations = [s['average_duration'] for s in stats.values()]

            fig.add_trace(
                go.Box(
                    y=durations,
                    name='Operation Durations',
                    marker_color=self.colors['secondary']
                ),
                row=row, col=col
            )

    def _add_optimization_score(self, fig, metrics: Dict[str, Any], row: int, col: int):
        """Add optimization score visualization"""
        if 'optimization_score' in metrics:
            score = metrics['optimization_score']

            fig.add_trace(
                go.Indicator(
                    mode="gauge+number",
                    value=score * 100,
                    title={'text': "Optimization Score"},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': self.colors['primary']},
                        'steps': [
                            {'range': [0, 50], 'color': self.colors['error']},
                            {'range': [50, 75], 'color': self.colors['warning']},
                            {'range': [75, 100], 'color': self.colors['primary']}
                        ]
                    }
                ),
                row=row, col=col
            )

    def create_trend_analysis_plot(
            self,
            metrics: Dict[str, Any],
            save_path: str = "trend_analysis.png"
    ):
        """Create detailed trend analysis plot"""
        try:
            plt.figure(figsize=(15, 10))

            # Create subplots
            gs = plt.GridSpec(2, 2)

            # Performance trend
            ax1 = plt.subplot(gs[0, :])
            self._plot_performance_trend(ax1, metrics)

            # Memory usage
            ax2 = plt.subplot(gs[1, 0])
            self._plot_memory_usage(ax2, metrics)

            # Cache effectiveness
            ax3 = plt.subplot(gs[1, 1])
            self._plot_cache_effectiveness(ax3, metrics)

            plt.tight_layout()
            plt.savefig(save_path)
            plt.close()

        except Exception as e:
            logger.error(f"Error creating trend analysis plot: {e}")

    def _plot_performance_trend(self, ax, metrics: Dict[str, Any]):
        """Plot performance trend"""
        if 'performance_trends' in metrics:
            trends = metrics['performance_trends']
            df = pd.DataFrame(trends).T

            sns.lineplot(
                data=df['moving_average'],
                ax=ax,
                color=self.colors['primary']
            )
            ax.set_title('Performance Trend')
            ax.set_xlabel('Time')
            ax.set_ylabel('Duration (s)')

    def _plot_memory_usage(self, ax, metrics: Dict[str, Any]):
        """Plot memory usage"""
        if 'memory_usage' in metrics:
            memory_data = metrics['memory_usage']

            ax.plot(
                memory_data['average'],
                color=self.colors['secondary'],
                label='Average Memory'
            )
            ax.axhline(
                y=memory_data['max'],
                color=self.colors['warning'],
                linestyle='--',
                label='Max Memory'
            )
            ax.set_title('Memory Usage')
            ax.legend()

    def _plot_cache_effectiveness(self, ax, metrics: Dict[str, Any]):
        """Plot cache effectiveness"""
        if 'cache_effectiveness' in metrics:
            cache_data = metrics['cache_effectiveness']

            ax.pie(
                [cache_data['hits'], cache_data['misses']],
                labels=['Hits', 'Misses'],
                colors=[self.colors['primary'], self.colors['error']],
                autopct='%1.1f%%'
            )
            ax.set_title('Cache Effectiveness')


# Example usage:
def visualize_optimization_metrics(metrics: Dict[str, Any]):
    visualizer = MetricsVisualizer(dark_mode=True)

    # Create interactive dashboard
    visualizer.create_performance_dashboard(metrics)

    # Create static trend analysis
    visualizer.create_trend_analysis_plot(metrics)