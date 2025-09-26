"""
Integrated Part B Analysis with Part A Metrics Comparison
==========================================================
Complete pipeline integrating synthetic price construction with Part A evaluation
"""

import time
import logging
from pathlib import Path
from typing import Dict, Union
import gc
import json
import numpy as np
import polars as pl
from datetime import datetime

# Import from the modules we created
from synthetic_evaluation_module import (
    SyntheticMetricsCalculator,
    ComparisonEngine,
    EnhancedVisualizer,
    evaluate_synthetic_with_part_a_metrics
)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ============================================================================
# MAIN INTEGRATED EXECUTION
# ============================================================================

def run_complete_part_b_analysis(
        provider_files: Dict[str, Union[str, Path]],
        part_a_metrics_path: Path,
        full_analysis: bool = True
):
    """
    Complete Part B analysis with Part A metrics comparison

    Args:
        provider_files: Dictionary mapping provider IDs to file paths
        part_a_metrics_path: Path to Part A detailed metrics JSON
        full_analysis: Whether to use full data or sample
    """

    logger.info("=" * 80)
    logger.info("PART B: SYNTHETIC MID-PRICE CONSTRUCTION WITH PART A EVALUATION")
    logger.info("=" * 80)

    # =========================================
    # STEP 1: Configuration
    # =========================================

    from config import AnalysisConfig
    from synthetic_midprice_system import (
        ModelConfig,
        SyntheticMidPriceModel,
        BacktestingEngine,
        SyntheticPriceVisualizer
    )

    # Part A config for metrics calculation
    part_a_config = AnalysisConfig(
        full_analysis=True,
        sample_size=1_000_000
    )

    # Part B config for synthetic model
    model_config = ModelConfig(
        full_analysis=True,
        output_dir=Path("synthetic_price_results")
    )

    # =========================================
    # STEP 2: Load Provider Data
    # =========================================

    logger.info("Loading provider data...")
    provider_data = {}

    for provider_id, file_path in provider_files.items():
        df = pl.read_parquet(
            file_path,
            columns=['timestamp', 'bid', 'ask'],
            use_pyarrow=True
        )

        # Sample if needed for testing
        if not full_analysis and len(df) > 1_000_000:
            logger.info(f"Sampling 1M records from {provider_id} for testing")
            df = df.tail(1_000_000)

        provider_data[provider_id] = df
        logger.info(f"Loaded {len(df):,} records for {provider_id}")

    # =========================================
    # STEP 3: Run Synthetic Price Construction
    # =========================================

    logger.info("\n" + "=" * 50)
    logger.info("PHASE 1: SYNTHETIC PRICE CONSTRUCTION")
    logger.info("=" * 50)

    # Initialize and run backtesting
    backtester = BacktestingEngine(model_config)
    backtest_results = backtester.run_backtest(provider_data)

    # Extract key results
    synthetic_df = backtest_results['synthetic_data']
    model_stats = backtest_results['model_stats']

    logger.info(f"Generated {len(synthetic_df):,} synthetic prices")
    logger.info(f"Filtered {model_stats['total_outliers_filtered']:,} outliers")

    # =========================================
    # STEP 4: Evaluate with Part A Metrics
    # =========================================

    logger.info("\n" + "=" * 50)
    logger.info("PHASE 2: PART A METRICS EVALUATION")
    logger.info("=" * 50)

    evaluation_results = evaluate_synthetic_with_part_a_metrics(
        synthetic_df=synthetic_df,
        original_data=provider_data,
        model_stats=model_stats,
        part_a_config=part_a_config,
        part_a_metrics_path=part_a_metrics_path,
        output_dir=model_config.output_dir
    )

    # =========================================
    # STEP 5: Create Enhanced Visualizations
    # =========================================

    logger.info("\n" + "=" * 50)
    logger.info("PHASE 3: COMPREHENSIVE VISUALIZATION")
    logger.info("=" * 50)

    # Original Part B visualizations
    visualizer_b = SyntheticPriceVisualizer(model_config.output_dir)
    visualizer_b.create_comparison_report(backtest_results, provider_data)

    # Enhanced comparison visualizations are already created in evaluate_synthetic_with_part_a_metrics

    # =========================================
    # STEP 6: Generate Final Summary Report
    # =========================================

    logger.info("\n" + "=" * 50)
    logger.info("PHASE 4: FINAL SUMMARY")
    logger.info("=" * 50)

    _generate_final_summary(
        backtest_results=backtest_results,
        evaluation_results=evaluation_results,
        part_a_metrics_path=part_a_metrics_path,
        output_dir=model_config.output_dir
    )

    # =========================================
    # STEP 7: Save All Results
    # =========================================

    _save_all_results(
        backtest_results=backtest_results,
        evaluation_results=evaluation_results,
        output_dir=model_config.output_dir
    )

    logger.info("\n" + "=" * 80)
    logger.info("✅ COMPLETE PART B ANALYSIS FINISHED SUCCESSFULLY")
    logger.info(f"📁 All results saved to: {model_config.output_dir}")
    logger.info("=" * 80)

    return {
        'backtest_results': backtest_results,
        'evaluation_results': evaluation_results,
        'synthetic_df': synthetic_df,
        'model_stats': model_stats
    }


def _generate_final_summary(backtest_results: Dict, evaluation_results: Dict,
                            part_a_metrics_path: Path, output_dir: Path):
    """Generate comprehensive final summary"""

    # Load Part A metrics for reference
    with open(part_a_metrics_path, 'r') as f:
        part_a_metrics = json.load(f)

    # Find best original provider
    best_provider = max(part_a_metrics.items(), key=lambda x: x[1]['total_score'])

    improvements = evaluation_results['improvements']
    synthetic_score = evaluation_results['synthetic_score']

    print("\n" + "█" * 80)
    print("                    FINAL ANALYSIS SUMMARY")
    print("█" * 80)

    print("\n🏆 COMPETITIVE RANKING")
    print("-" * 50)

    # Print ranking table from evaluation results
    comparison_table = evaluation_results['comparison_table']
    for entry in sorted(comparison_table, key=lambda x: x['Total Score'], reverse=True):
        marker = "⭐" if entry['Provider'] == 'Synthetic' else "  "
        print(f"{marker} {entry['Provider']:15} Score: {entry['Total Score']:.4f}")

    print("\n📊 KEY PERFORMANCE METRICS")
    print("-" * 50)

    # Model performance
    model_stats = backtest_results['model_stats']
    print(f"Total Ticks Processed:     {model_stats['total_ticks_processed']:>12,}")
    print(f"Outliers Filtered:         {model_stats['total_outliers_filtered']:>12,}")
    print(
        f"Filtering Rate:            {model_stats['total_outliers_filtered'] / model_stats['total_ticks_processed'] * 100:>11.2f}%")
    print(f"Synthetic Prices Created:  {model_stats['synthetic_prices_generated']:>12,}")

    print("\n💡 SYNTHETIC PRICE ADVANTAGES")
    print("-" * 50)

    advantages = []

    # Check each dimension for improvements
    for dim, data in improvements['dimension_improvements'].items():
        if data['improvement_pct'] > 0:
            dim_name = dim.replace('_', ' ').title()
            advantages.append(f"✓ {dim_name}: +{data['improvement_pct']:.1f}% improvement")

    # Special advantages
    advantages.append("✓ Zero Spread: Eliminates bid-ask spread completely")
    advantages.append("✓ Outlier Protection: Real-time anomaly filtering")
    advantages.append("✓ Adaptive Weighting: Dynamic provider quality assessment")

    for advantage in advantages:
        print(advantage)

    print("\n📈 IMPROVEMENT OVER BEST ORIGINAL PROVIDER")
    print("-" * 50)
    print(f"Best Original: {best_provider[0]} (Score: {best_provider[1]['total_score']:.4f})")
    print(f"Synthetic:     Score: {synthetic_score['total_score']:.4f}")
    print(f"Improvement:   {improvements['overall_improvement_pct']:+.2f}%")

    print("\n🎯 RECOMMENDATION")
    print("-" * 50)

    if synthetic_score['total_score'] > best_provider[1]['total_score']:
        print("✅ STRONGLY RECOMMEND: Adopt synthetic mid-price construction")
        print("   Rationale: Superior performance across multiple dimensions")
        print("   Key Benefit: Zero spread with improved data quality")
    else:
        print("⚠️ CONDITIONAL RECOMMENDATION: Consider synthetic for specific use cases")
        print("   Best for: High-frequency trading where spread costs matter")

    print("\n" + "█" * 80)


def _save_all_results(backtest_results: Dict, evaluation_results: Dict, output_dir: Path):
    """Save all analysis results in organized structure"""

    # Create organized directory structure
    (output_dir / "metrics").mkdir(exist_ok=True)
    (output_dir / "visualizations").mkdir(exist_ok=True)
    (output_dir / "reports").mkdir(exist_ok=True)

    # Save metrics
    metrics_path = output_dir / "metrics" / "complete_metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump({
            'synthetic_metrics': evaluation_results['synthetic_metrics'],
            'synthetic_score': evaluation_results['synthetic_score'],
            'improvements': evaluation_results['improvements'],
            'model_statistics': backtest_results['model_stats'],
            'comparison_table': evaluation_results['comparison_table']
        }, f, indent=2, default=str)

    # Save model statistics
    stats_path = output_dir / "metrics" / "model_statistics.json"
    with open(stats_path, 'w') as f:
        json.dump(backtest_results['model_stats'], f, indent=2)

    # Save improvements
    improvements_path = output_dir / "metrics" / "improvements.json"
    with open(improvements_path, 'w') as f:
        json.dump(evaluation_results['improvements'], f, indent=2, default=str)

    logger.info(f"Results saved to {output_dir}")


# ============================================================================
# QUICK START EXAMPLE
# ============================================================================

def quick_start_example():
    """
    Quick start example showing how to run the complete analysis
    """

    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║         PART B: SYNTHETIC MID-PRICE CONSTRUCTION                  ║
    ║              WITH PART A METRICS EVALUATION                       ║
    ╚══════════════════════════════════════════════════════════════════╝

    This analysis will:
    1. Load tick data from multiple providers
    2. Construct optimal synthetic mid-price using event-driven model
    3. Evaluate synthetic price using Part A metrics
    4. Compare synthetic performance against original providers
    5. Generate comprehensive visualizations and reports

    Requirements:
    - Provider data files (parquet format)
    - Part A metrics JSON file
    - ~8GB RAM for 50M records
    """)

    # Example configuration
    provider_files = {
        'Provider_A': Path('0.parquet'),
        'Provider_B': Path('1.parquet'),
        'Provider_C': Path('2.parquet')
    }

    part_a_metrics_path = Path('tick_analysis_results/part_a_detailed_metrics.json')

    # Check if files exist
    for provider, filepath in provider_files.items():
        if not filepath.exists():
            print(f"❌ File not found: {filepath}")
            print("Please update file paths in the configuration")
            return

    if not part_a_metrics_path.exists():
        print(f"❌ Part A metrics not found: {part_a_metrics_path}")
        print("Please run Part A analysis first")
        return

    print("\n✅ All files found. Starting analysis...")
    print("=" * 70)

    # Run complete analysis
    results = run_complete_part_b_analysis(
        provider_files=provider_files,
        part_a_metrics_path=part_a_metrics_path,
        full_analysis=True  # Set to True for full 50M records
    )

    print("\n✅ Analysis complete!")
    print(f"📁 Results saved to: synthetic_price_results/")
    print("\nKey output files:")
    print("  - synthetic_comparison_report.txt : Detailed comparison report")
    print("  - part_b_comparison_dashboard.html : Interactive visualizations")
    print("  - improvement_waterfall.html : Improvement analysis")
    print("  - metrics/complete_metrics.json : All metrics data")

    return results


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    # Run the complete integrated analysis

    # Option 1: Quick start with example
    # results = quick_start_example()

    # Option 2: Direct execution with your configuration
    provider_files = {
        'Provider_A': Path('0.parquet'),
        'Provider_B': Path('1.parquet'),
        'Provider_C': Path('2.parquet')
    }

    part_a_metrics_path = Path('tick_analysis_results/part_a_detailed_metrics.json')

    # Check files exist
    files_ok = True
    for provider, filepath in provider_files.items():
        if not filepath.exists():
            logger.error(f"File not found: {filepath}")
            files_ok = False

    if not part_a_metrics_path.exists():
        logger.error(f"Part A metrics not found: {part_a_metrics_path}")
        files_ok = False

    if files_ok:
        # Run analysis
        results = run_complete_part_b_analysis(
            provider_files=provider_files,
            part_a_metrics_path=part_a_metrics_path,
            full_analysis=True  # Use full data
        )
    else:
        logger.error("Please check file paths and try again")

    # Clean up
    gc.collect()