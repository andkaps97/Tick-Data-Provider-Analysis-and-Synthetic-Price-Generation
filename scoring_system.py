"""
Dynamic Scoring and Ranking System
=================================
Advanced weighted scoring system with 25+ metrics for provider evaluation
"""

import pandas as pd
from typing import Dict, List

class DynamicScoringSystem:
    """Advanced weighted scoring system with 25+ metrics"""
    
    def __init__(self):
        # Define dimension weights (must sum to 1.0)
        self.dimension_weights = {
            'data_quality': 0.30,
            'latency_performance': 0.25,
            'microstructure': 0.20,
            'reliability': 0.15,
            'coverage': 0.07,
            'cost_benefit': 0.03
        }
        
        # Define sub-metric weights within each dimension
        self.metric_weights = {
            'data_quality': {
                'tick_completeness': 0.15,
                'price_continuity_score': 0.15,
                'spread_consistency': 0.15,
                'negative_spread_incidents': 0.10,
                'zero_price_frequency': 0.10,
                'timestamp_duplicates': 0.10,
                'price_quality_score': 0.15,
                'timestamp_accuracy_score': 0.10
            },
            'latency_performance': {
                'latency_stability': 0.25,
                'tick_rate_consistency': 0.25,
                'dead_time_score': 0.25,
                'peak_hour_score': 0.25
            },
            'microstructure': {
                'effective_spread_consistency': 0.20,
                'price_impact': 0.20,
                'volatility_clustering': 0.15,
                'fat_tail_score': 0.15,
                'jump_frequency': 0.15,
                'order_flow_balance': 0.15
            },
            'reliability': {
                'gap_rate': 0.30,
                'consistency_score': 0.30,
                'error_rate': 0.25,
                'overnight_gaps': 0.15
            },
            'coverage': {
                'trading_hours_coverage': 0.40,
                'extended_hours_coverage': 0.20,
                'weekday_coverage': 0.20,
                'density_score': 0.20
            },
            'cost_benefit': {
                'spread_efficiency': 0.40,
                'processing_efficiency': 0.35,
                'quality_adjusted_value': 0.25
            }
        }
    
    def calculate_weighted_score(self, metrics: Dict) -> Dict:
        """Calculate comprehensive weighted score"""
        
        detailed_scores = {}
        dimension_scores = {}
        
        for dimension, weight in self.dimension_weights.items():
            if dimension in metrics['dimensions']:
                # Use the pre-calculated overall score for each dimension
                dim_score = metrics['dimensions'][dimension].get('overall_score', 0)
                dimension_scores[dimension] = {
                    'raw_score': dim_score,
                    'weighted_score': dim_score * weight,
                    'weight': weight
                }
        
        # Calculate total score
        total_score = sum(d['weighted_score'] for d in dimension_scores.values())
        
        return {
            'total_score': total_score,
            'dimension_scores': dimension_scores,
            'provider_id': metrics['provider_id'],
            'total_records': metrics['total_records']
        }
    
    def rank_providers(self, all_scores: List[Dict]) -> pd.DataFrame:
        """Rank providers based on weighted scores"""
        
        ranking_data = []
        for score in all_scores:
            row = {
                'Provider': score['provider_id'],
                'Total Score': score['total_score'],
                'Records': score['total_records']
            }
            
            # Add dimension scores
            for dim, scores in score['dimension_scores'].items():
                row[f'{dim.replace("_", " ").title()}'] = scores['raw_score']
                row[f'{dim.replace("_", " ").title()} (Weighted)'] = scores['weighted_score']
            
            ranking_data.append(row)
        
        df = pd.DataFrame(ranking_data)
        df = df.sort_values('Total Score', ascending=False)
        df['Rank'] = range(1, len(df) + 1)
        
        return df