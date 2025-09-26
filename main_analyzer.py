"""
Main Analysis Pipeline and Orchestrator
======================================
Complete analysis orchestrator for tick data provider evaluation
"""

import time
import logging
from pathlib import Path
from typing import Dict, Union
import gc
import json
import numpy as np
from datetime import datetime
from config import AnalysisConfig
from data_processing import DataLoader, DataPreprocessor
from metrics_calculator import MetricsCalculator
from scoring_system import DynamicScoringSystem
from visualization import VisualizationEngine

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class TickDataAnalyzer:
    """Main analysis orchestrator"""
    
    def __init__(self, config: AnalysisConfig):
        self.config = config
        self.loader = DataLoader(config)
        self.preprocessor = DataPreprocessor(config)
        self.calculator = MetricsCalculator(config)
        self.scoring = DynamicScoringSystem()
        self.visualizer = VisualizationEngine(config.output_dir)
        
        self.results = {
            'preprocessing_stats': {},
            'metrics': [],
            'scores': [],
            'ranking': None,
            'recommendation': None
        }
    
    def analyze_provider(self, file_path: Union[str, Path], provider_id: str) -> tuple:
        """Complete analysis pipeline for single provider"""
        
        logger.info(f"Starting analysis for {provider_id}")
        start_time = time.time()
        
        # Load data
        df = self.loader.load_provider_data(file_path, provider_id)
        
        # Preprocess
        df_clean, prep_stats = self.preprocessor.preprocess_data(df, provider_id)
        self.results['preprocessing_stats'][provider_id] = prep_stats
        
        # Calculate metrics
        metrics = self.calculator.calculate_all_metrics(df_clean, provider_id)
        
        # Calculate score
        score = self.scoring.calculate_weighted_score(metrics)
        
        elapsed = time.time() - start_time
        logger.info(f"Completed {provider_id} analysis in {elapsed:.2f} seconds")
        
        return metrics, score

    def _save_detailed_metrics(self):
        """Save detailed metrics for Part B comparison"""

        # Prepare detailed metrics dictionary
        detailed_metrics = {}

        for i, metrics in enumerate(self.results['metrics']):
            provider_id = metrics['provider_id']

            # Extract all dimension scores and individual metrics
            detailed_metrics[provider_id] = {
                'total_score': self.results['scores'][i]['total_score'],
                'dimension_scores': {},
                'raw_metrics': {}
            }

            # Save dimension scores with both score value and individual metrics
            for dim_name, dim_data in metrics['dimensions'].items():
                detailed_metrics[provider_id]['dimension_scores'][dim_name] = {
                    'score': dim_data['overall_score'],
                    'metrics': {}
                }

                # Save individual metric values within each dimension
                for metric_name, metric_value in dim_data.items():
                    if metric_name != 'overall_score' and isinstance(metric_value, (int, float)):
                        detailed_metrics[provider_id]['dimension_scores'][dim_name]['metrics'][
                            metric_name] = metric_value

            # Save raw statistical metrics if available
            if 'statistics' in metrics:
                detailed_metrics[provider_id]['raw_metrics'] = metrics['statistics']

            # Add weighted scores from scoring system
            if i < len(self.results['scores']):
                score_data = self.results['scores'][i]
                if 'dimension_scores' in score_data:
                    for dim, dim_scores in score_data['dimension_scores'].items():
                        if dim in detailed_metrics[provider_id]['dimension_scores']:
                            detailed_metrics[provider_id]['dimension_scores'][dim]['raw_score'] = dim_scores.get(
                                'raw_score', 0)
                            detailed_metrics[provider_id]['dimension_scores'][dim]['weighted_score'] = dim_scores.get(
                                'weighted_score', 0)

        # Save to JSON file
        metrics_path = self.config.output_dir / 'part_a_detailed_metrics.json'
        with open(metrics_path, 'w') as f:
            json.dump(detailed_metrics, f, indent=2, default=str)

        logger.info(f"Detailed metrics saved to {metrics_path}")

        # Also save dimension weights for reference
        weights = {
            'dimension_weights': self.scoring.dimension_weights,
            'metric_weights': {}
        }

        # Extract metric weights if available
        if hasattr(self.scoring, 'metric_weights'):
            weights['metric_weights'] = self.scoring.metric_weights

        weights_path = self.config.output_dir / 'scoring_weights.json'
        with open(weights_path, 'w') as f:
            json.dump(weights, f, indent=2)

        logger.info(f"Scoring weights saved to {weights_path}")

        # Save a summary report for easy reference
        summary = {
            'analysis_timestamp': datetime.now().isoformat(),
            'configuration': {
                'full_analysis': self.config.full_analysis,
                'sample_size': self.config.sample_size
            },
            'provider_rankings': [],
            'best_provider': None,
            'dimension_summary': {}
        }

        # Add rankings
        if self.results['ranking'] is not None:
            for _, row in self.results['ranking'].iterrows():
                summary['provider_rankings'].append({
                    'rank': int(row['Rank']),
                    'provider': row['Provider'],
                    'total_score': float(row['Total Score'])
                })
            summary['best_provider'] = summary['provider_rankings'][0]['provider']

        # Add dimension averages
        dimensions = list(detailed_metrics[list(detailed_metrics.keys())[0]]['dimension_scores'].keys())
        for dim in dimensions:
            scores = [detailed_metrics[p]['dimension_scores'][dim]['score']
                      for p in detailed_metrics.keys()]
            summary['dimension_summary'][dim] = {
                'mean': float(np.mean(scores)),
                'std': float(np.std(scores)),
                'min': float(min(scores)),
                'max': float(max(scores))
            }

        summary_path = self.config.output_dir / 'part_a_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

        logger.info(f"Analysis summary saved to {summary_path}")

    # MODIFY THE EXISTING analyze_all_providers METHOD:
    def analyze_all_providers(self, file_paths: Dict[str, Union[str, Path]]) -> None:
        """Analyze all providers and generate comprehensive report"""

        logger.info(f"Starting comprehensive analysis of {len(file_paths)} providers")
        logger.info(f"Mode: {'FULL DATA' if self.config.full_analysis else 'SAMPLE DATA'}")

        # Analyze each provider
        for provider_id, file_path in file_paths.items():
            metrics, score = self.analyze_provider(file_path, provider_id)
            self.results['metrics'].append(metrics)
            self.results['scores'].append(score)

        # Rank providers
        self.results['ranking'] = self.scoring.rank_providers(self.results['scores'])

        # Generate recommendation
        self._generate_recommendation()

        # Create visualizations
        self.visualizer.create_comprehensive_report(
            self.results['metrics'],
            self.results['scores'],
            self.results['ranking']
        )

        # Save results
        self._save_results()

        # ADD THIS LINE - Save detailed metrics for Part B comparison
        self._save_detailed_metrics()

        # Print summary
        self._print_summary()
    
    def _generate_recommendation(self):
        """Generate detailed recommendation based on analysis"""
        
        ranking = self.results['ranking']
        best_provider = ranking.iloc[0]['Provider']
        best_score = ranking.iloc[0]['Total Score']
        
        # Analyze strengths and weaknesses
        best_metrics = next(m for m in self.results['metrics'] if m['provider_id'] == best_provider)
        
        strengths = []
        weaknesses = []
        
        for dim, data in best_metrics['dimensions'].items():
            if data['overall_score'] > 0.8:
                strengths.append(dim.replace('_', ' ').title())
            elif data['overall_score'] < 0.5:
                weaknesses.append(dim.replace('_', ' ').title())
        
        self.results['recommendation'] = {
            'recommended_provider': best_provider,
            'score': best_score,
            'strengths': strengths,
            'weaknesses': weaknesses,
            'confidence': 'High' if best_score > 0.8 else 'Medium' if best_score > 0.6 else 'Low'
        }
    
    def _save_results(self):
        """Save analysis results to human-readable files."""
        
        # 1. Save the detailed ranking to a CSV file
        ranking_df = self.results['ranking']
        csv_path = self.config.output_dir / 'provider_ranking.csv'
        ranking_df.to_csv(csv_path, index=False)
        
        # 2. Create a comprehensive text report
        report_path = self.config.output_dir / 'summary_report.txt'
        with open(report_path, 'w', encoding='utf-8') as f:
            # Report Title
            f.write("=====================================================\n")
            f.write("   Comprehensive Tick Data Provider Analysis Report\n")
            f.write("=====================================================\n\n")
            
            # Recommendation Section
            f.write("🎯 EXECUTIVE SUMMARY & RECOMMENDATION\n")
            f.write("----------------------------------------\n")
            rec = self.results['recommendation']
            f.write(f"Recommended Provider: {rec['recommended_provider']}\n")
            f.write(f"Final Score: {rec['score']:.4f}\n")
            f.write(f"Confidence Level: {rec['confidence']}\n\n")
            f.write("Key Strengths:\n")
            f.write(f"  - {', '.join(rec['strengths']) if rec['strengths'] else 'N/A'}\n")
            f.write("Areas for Improvement:\n")
            f.write(f"  - {', '.join(rec['weaknesses']) if rec['weaknesses'] else 'N/A'}\n\n")
            
            # Ranking Table Section
            f.write("📊 DETAILED PROVIDER RANKING\n")
            f.write("----------------------------------------\n")
            f.write(ranking_df[['Rank', 'Provider', 'Total Score']].to_string(index=False))
            f.write("\n\n")
            
            # Dimension Scores Section
            f.write("📈 DIMENSION SCORE BREAKDOWN\n")
            f.write("----------------------------------------\n")
            for score_data in self.results['scores']:
                provider = score_data['provider_id']
                total_score = score_data['total_score']
                f.write(f"\nProvider: {provider} (Total Score: {total_score:.4f})\n")
                f.write("~~~~~~~~~~~~~~~~~~~~~~~~\n")
                for dim, values in score_data['dimension_scores'].items():
                    dim_name = dim.replace('_', ' ').title()
                    raw_score = values['raw_score']
                    weighted_score = values['weighted_score']
                    f.write(f"  - {dim_name:<25}: {raw_score:.4f} (Weighted: {weighted_score:.4f})\n")
            f.write("\n")
        
        logger.info(f"Human-readable report saved to {report_path}")
        logger.info(f"CSV ranking saved to {csv_path}")
    
    def _print_summary(self):
        """Print a summary of the analysis results to the console."""
        print("\n" + "=" * 50)
        print("      Tick Data Provider Analysis Summary")
        print("=" * 50 + "\n")
        
        # Print Recommendation
        recommendation = self.results.get('recommendation')
        if recommendation:
            print("--- Recommendation ---")
            print(f"🥇 Best Provider: {recommendation['recommended_provider']} (Score: {recommendation['score']:.4f})")
            print(f"   Confidence: {recommendation['confidence']}")
            print(f"   Strengths: {', '.join(recommendation['strengths']) if recommendation['strengths'] else 'N/A'}")
            print("\n")
        else:
            print("No recommendation generated.\n")
        
        # Print Ranking Table
        ranking = self.results.get('ranking')
        if ranking is not None:
            print("--- Final Ranking ---")
            summary_table = ranking[['Rank', 'Provider', 'Total Score']].copy()
            summary_table.rename(columns={'Total Score': 'Score'}, inplace=True)
            print(summary_table.to_string(index=False))
            print("\n")
        else:
            print("No ranking table generated.\n")
        
        print("=" * 50)
        print(f"✅ Analysis complete. Detailed reports are in the '{self.config.output_dir}' directory.")


def main():
    """Main execution function"""
    
    # Initialize configuration
    config = AnalysisConfig(
        full_analysis=True,  # Set to True for full data analysis
        sample_size=1_000_000  # Sample size for testing
    )
    
    # Define provider file paths
    # Update these paths to match your actual file locations
    provider_files = {
        'Provider_A': '0.parquet',
        'Provider_B': '1.parquet',
        'Provider_C': '2.parquet'
    }
    
    # Check if files exist
    for provider, filepath in provider_files.items():
        if not Path(filepath).exists():
            logger.warning(f"File not found for {provider}: {filepath}")
            logger.info("Please update the file paths in the main() function to match your actual data files")
            return
    
    # Initialize analyzer
    analyzer = TickDataAnalyzer(config)
    
    try:
        # Run comprehensive analysis
        analyzer.analyze_all_providers(provider_files)
        
    except Exception as e:
        logger.error(f"Analysis failed: {str(e)}")
        import traceback
        traceback.print_exc()
        raise
    
    finally:
        # Clean up memory
        gc.collect()


if __name__ == "__main__":
    # Run analysis
    main()