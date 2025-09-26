"""
Visualization and Reporting Engine
=================================
Create comprehensive visualizations and reports for tick data analysis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)

class VisualizationEngine:
    """Create comprehensive visualizations for analysis results"""
    
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
    
    def create_comprehensive_report(self,
                                   all_metrics: List[Dict],
                                   all_scores: List[Dict],
                                   ranking_df: pd.DataFrame):
        """Generate complete visual report"""
        
        # 1. Provider Comparison Dashboard
        self._create_dashboard(all_scores, ranking_df)
        
        # 2. Dimension Analysis
        self._create_dimension_analysis(all_scores)
        
        # 3. Time Series Analysis
        self._create_time_series_analysis(all_metrics)
        
        # 4. Microstructure Comparison
        self._create_microstructure_comparison(all_metrics)
        
        logger.info(f"Visualizations saved to {self.output_dir}")
    
    def _create_dashboard(self, all_scores: List[Dict], ranking_df: pd.DataFrame):
        """Create main comparison dashboard"""
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Provider Ranking', 'Dimension Scores',
                           'Score Distribution', 'Weighted Contribution'),
            specs=[[{'type': 'bar'}, {'type': 'scatter'}],
                   [{'type': 'box'}, {'type': 'bar'}]]
        )
        
        # Provider ranking bar chart
        fig.add_trace(
            go.Bar(x=[s['provider_id'] for s in all_scores],
                   y=[s['total_score'] for s in all_scores],
                   name='Total Score',
                   marker_color='lightblue'),
            row=1, col=1
        )
        
        # Dimension scores radar chart (simplified to scatter for subplots)
        for score in all_scores:
            dimensions = list(score['dimension_scores'].keys())
            values = [score['dimension_scores'][d]['raw_score'] for d in dimensions]
            fig.add_trace(
                go.Scatter(x=dimensions, y=values, mode='lines+markers',
                          name=score['provider_id']),
                row=1, col=2
            )
        
        # Score distribution box plot
        for dim in ['data_quality', 'latency_performance', 'microstructure']:
            values = [s['dimension_scores'][dim]['raw_score'] for s in all_scores if dim in s['dimension_scores']]
            fig.add_trace(
                go.Box(y=values, name=dim.replace('_', ' ').title()),
                row=2, col=1
            )
        
        # Weighted contribution stacked bar
        providers = [s['provider_id'] for s in all_scores]
        if all_scores:
            for dim in all_scores[0]['dimension_scores'].keys():
                values = [s['dimension_scores'][dim]['weighted_score'] for s in all_scores if
                         dim in s['dimension_scores']]
                fig.add_trace(
                    go.Bar(x=providers, y=values, name=dim.replace('_', ' ').title()),
                    row=2, col=2
                )
        
        fig.update_layout(height=800, showlegend=True,
                         title_text="Tick Data Provider Analysis Dashboard")
        fig.write_html(self.output_dir / "dashboard.html")
    
    def _create_dimension_analysis(self, all_scores: List[Dict]):
        """Create detailed dimension analysis"""
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('Dimension Score Analysis', fontsize=16)
        
        if not all_scores:
            return
        dimensions = list(all_scores[0]['dimension_scores'].keys())
        
        for idx, dim in enumerate(dimensions):
            ax = axes[idx // 3, idx % 3]
            
            providers = []
            scores = []
            for score in all_scores:
                if dim in score['dimension_scores']:
                    providers.append(score['provider_id'])
                    scores.append(score['dimension_scores'][dim]['raw_score'])
            
            ax.bar(providers, scores, color=sns.color_palette()[idx])
            ax.set_title(dim.replace('_', ' ').title())
            ax.set_ylabel('Score')
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for i, (p, s) in enumerate(zip(providers, scores)):
                ax.text(i, s + 0.02, f'{s:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "dimension_analysis.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_time_series_analysis(self, all_metrics: List[Dict]):
        """Create time series analysis plots"""
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Time Series Metrics Comparison', fontsize=16)
        
        # Extract time series metrics
        for metric in all_metrics:
            provider = metric['provider_id']
            
            # Latency percentiles
            latency_data = metric['dimensions']['latency_performance']
            percentiles = ['p50_latency_us', 'p95_latency_us', 'p99_latency_us']
            values = [latency_data.get(p, 0) / 1000 for p in percentiles]  # Convert to ms
            
            axes[0, 0].plot(['P50', 'P95', 'P99'], values, marker='o', label=provider)
            axes[0, 0].set_title('Latency Percentiles')
            axes[0, 0].set_ylabel('Latency (ms)')
            axes[0, 0].legend()
            
            # Spread statistics
            microstructure = metric['dimensions']['microstructure']
            axes[0, 1].bar(provider, microstructure.get('effective_spread_mean_bps', 0))
            axes[0, 1].set_title('Mean Effective Spread')
            axes[0, 1].set_ylabel('Basis Points')
            
            # Coverage metrics
            coverage = metric['dimensions']['coverage']
            coverage_types = ['trading_hours_coverage', 'extended_hours_coverage']
            coverage_values = [coverage.get(ct, 0) for ct in coverage_types]
            
            x = np.arange(len(coverage_types))
            width = 0.25
            provider_idx = all_metrics.index(metric)
            axes[1, 0].bar(x + provider_idx * width, coverage_values, width, label=provider)
        
        axes[1, 0].set_xlabel('Coverage Type')
        axes[1, 0].set_ylabel('Coverage Ratio')
        axes[1, 0].set_title('Coverage Comparison')
        axes[1, 0].set_xticks(x + width)
        axes[1, 0].set_xticklabels(['Trading Hours', 'Extended Hours'])
        axes[1, 0].legend()
        
        # Reliability metrics
        for metric in all_metrics:
            provider = metric['provider_id']
            reliability = metric['dimensions']['reliability']
            axes[1, 1].scatter(provider, reliability.get('consistency_score', 0), s=100)
        
        axes[1, 1].set_title('Consistency Score')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "time_series_analysis.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_microstructure_comparison(self, all_metrics: List[Dict]):
        """Create microstructure comparison plots"""
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Return Distribution', 'Spread Distribution',
                           'Price Impact', 'Market Quality Score')
        )
        
        for metric in all_metrics:
            provider = metric['provider_id']
            micro = metric['dimensions']['microstructure']
            
            # Return characteristics
            fig.add_trace(
                go.Scatter(x=['Skewness', 'Kurtosis'],
                          y=[micro.get('return_skewness', 0), micro.get('return_kurtosis', 0)],
                          mode='markers+lines',
                          name=provider,
                          marker=dict(size=10)),
                row=1, col=1
            )
            
            # Spread efficiency
            fig.add_trace(
                go.Bar(x=[provider],
                       y=[metric['dimensions']['cost_benefit'].get('spread_efficiency', 0)],
                       name=provider,
                       showlegend=False),
                row=1, col=2
            )
            
            # Price impact
            fig.add_trace(
                go.Bar(x=[provider],
                       y=[micro.get('price_impact', 0) * 10000],  # Convert to bps
                       name=provider,
                       showlegend=False),
                row=2, col=1
            )
            
            # Overall microstructure score
            fig.add_trace(
                go.Bar(x=[provider],
                       y=[micro.get('overall_score', 0)],
                       name=provider,
                       showlegend=False),
                row=2, col=2
            )
        
        fig.update_layout(height=700, title_text="Market Microstructure Analysis")
        fig.update_yaxes(title_text="Value", row=1, col=1)
        fig.update_yaxes(title_text="Efficiency", row=1, col=2)
        fig.update_yaxes(title_text="Impact (bps)", row=2, col=1)
        fig.update_yaxes(title_text="Score", row=2, col=2)
        
        fig.write_html(self.output_dir / "microstructure_comparison.html")