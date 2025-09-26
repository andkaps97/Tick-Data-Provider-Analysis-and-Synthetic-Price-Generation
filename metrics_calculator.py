"""
Comprehensive Metrics Calculation System
=======================================
Calculate all 25+ metrics across 6 dimensions for tick data evaluation
"""

import polars as pl
import numpy as np
from typing import Dict
from scipy import stats
import logging

from config import AnalysisConfig
from numba_utils import (
    calculate_tick_completeness_numba, 
    detect_price_jumps_numba
)

logger = logging.getLogger(__name__)

class MetricsCalculator:
    """Calculate all 25+ metrics across 6 dimensions"""
    
    def __init__(self, config: AnalysisConfig):
        self.config = config
    
    def calculate_all_metrics(self, df: pl.DataFrame, provider_id: str) -> Dict:
        """Calculate comprehensive metrics for provider evaluation"""
        logger.info(f"Calculating metrics for {provider_id}")
        
        metrics = {
            'provider_id': provider_id,
            'total_records': len(df),
            'dimensions': {}
        }
        
        # Calculate all dimensions
        metrics['dimensions']['data_quality'] = self._calculate_data_quality_metrics(df)
        metrics['dimensions']['latency_performance'] = self._calculate_latency_metrics(df)
        metrics['dimensions']['microstructure'] = self._calculate_microstructure_metrics(df)
        metrics['dimensions']['reliability'] = self._calculate_reliability_metrics(df)
        metrics['dimensions']['coverage'] = self._calculate_coverage_metrics(df)
        metrics['dimensions']['cost_benefit'] = self._calculate_cost_benefit_metrics(df)
        
        return metrics
    
    def _calculate_data_quality_metrics(self, df: pl.DataFrame) -> Dict:
        """Dimension 1: Data Quality & Integrity metrics"""
        
        # Convert timestamps for Numba functions
        timestamps_ns = df['timestamp'].to_numpy().astype(np.int64)
        expected_interval_ns = int(self.config.expected_tick_frequency_ms * 1e6)
        
        # Calculate key metrics
        tick_completeness = calculate_tick_completeness_numba(timestamps_ns, expected_interval_ns)
        
        mid_prices = df['mid_price'].to_numpy()
        price_jumps = detect_price_jumps_numba(mid_prices, threshold=0.05)
        price_continuity_score = 1 - (np.sum(price_jumps) / len(price_jumps))
        
        spread_consistency = 1 - (df['spread'].std() / df['spread'].mean() if df['spread'].mean() > 0 else 0)
        
        negative_spreads = df.filter(pl.col('spread') <= 0).height
        zero_price_freq = df.filter((pl.col('bid') == 0) | (pl.col('ask') == 0)).height
        timestamp_duplicates = df.group_by('timestamp').count().filter(pl.col('count') > 1).height
        
        # Calculate sub-scores
        price_quality_score = (
            tick_completeness * 0.25 +
            price_continuity_score * 0.20 +
            spread_consistency * 0.20 +
            (1 - min(negative_spreads / len(df), 1)) * 0.20 +
            (1 - min(zero_price_freq / len(df), 1)) * 0.15
        )
        
        timestamp_accuracy_score = 1 - min(timestamp_duplicates / len(df), 1)
        
        return {
            'tick_completeness': tick_completeness,
            'price_continuity_score': price_continuity_score,
            'spread_consistency': spread_consistency,
            'negative_spread_incidents': negative_spreads,
            'zero_price_frequency': zero_price_freq,
            'timestamp_duplicates': timestamp_duplicates,
            'price_quality_score': price_quality_score,
            'timestamp_accuracy_score': timestamp_accuracy_score,
            'overall_score': price_quality_score * 0.4 + timestamp_accuracy_score * 0.3 + spread_consistency * 0.3
        }
    
    def _calculate_latency_metrics(self, df: pl.DataFrame) -> Dict:
        """Dimension 2: Latency & Performance metrics"""
        
        tick_intervals = df['tick_interval_us'].drop_nulls().to_numpy()
        
        if len(tick_intervals) > 0:
            mean_latency = np.mean(tick_intervals)
            median_latency = np.median(tick_intervals)
            p50_latency = np.percentile(tick_intervals, 50)
            p95_latency = np.percentile(tick_intervals, 95)
            p99_latency = np.percentile(tick_intervals, 99)
            latency_std = np.std(tick_intervals)
            
            latency_stability = 1 / (1 + latency_std / mean_latency) if mean_latency > 0 else 0
            
            actual_tick_rate = 1e6 / median_latency if median_latency > 0 else 0
            expected_tick_rate = self.config.ticks_per_second
            tick_rate_consistency = min(actual_tick_rate / expected_tick_rate, 1) if expected_tick_rate > 0 else 0
            
            dead_time_threshold = self.config.expected_tick_frequency_ms * 10 * 1000
            dead_periods = np.sum(tick_intervals > dead_time_threshold)
            dead_time_score = 1 - min(dead_periods / len(tick_intervals), 1)
            
            # Peak hour performance
            peak_hours_df = df.filter((pl.col('hour') >= 14) & (pl.col('hour') <= 18))
            if len(peak_hours_df) > 0:
                peak_intervals = peak_hours_df['tick_interval_us'].drop_nulls().to_numpy()
                peak_performance = np.median(peak_intervals) if len(peak_intervals) > 0 else mean_latency
                peak_hour_score = min(median_latency / peak_performance, 1) if peak_performance > 0 else 0
            else:
                peak_hour_score = 0.5
        else:
            mean_latency = median_latency = p50_latency = p95_latency = p99_latency = 0
            latency_std = latency_stability = tick_rate_consistency = dead_time_score = peak_hour_score = 0
        
        latency_score = (
            latency_stability * 0.25 +
            tick_rate_consistency * 0.25 +
            dead_time_score * 0.25 +
            peak_hour_score * 0.25
        )
        
        return {
            'mean_latency_us': mean_latency,
            'median_latency_us': median_latency,
            'p50_latency_us': p50_latency,
            'p95_latency_us': p95_latency,
            'p99_latency_us': p99_latency,
            'latency_std': latency_std,
            'latency_stability': latency_stability,
            'tick_rate_consistency': tick_rate_consistency,
            'dead_time_score': dead_time_score,
            'peak_hour_score': peak_hour_score,
            'overall_score': latency_score
        }
    
    def _calculate_microstructure_metrics(self, df: pl.DataFrame) -> Dict:
        """Dimension 3: Market Microstructure Accuracy metrics"""
        
        effective_spread_mean = df['relative_spread_bps'].mean()
        effective_spread_std = df['relative_spread_bps'].std()
        
        returns = df['mid_return'].drop_nulls().to_numpy()
        if len(returns) > 0:
            price_impact = np.mean(np.abs(returns))
            
            squared_returns = returns ** 2
            if len(squared_returns) > 1:
                volatility_clustering = np.corrcoef(squared_returns[:-1], squared_returns[1:])[0, 1]
            else:
                volatility_clustering = 0
            
            return_skewness = stats.skew(returns)
            return_kurtosis = stats.kurtosis(returns)
            fat_tail_score = min(abs(return_kurtosis) / 3, 1)
            
            jumps = detect_price_jumps_numba(df['mid_price'].to_numpy(), threshold=0.02)
            jump_frequency = np.sum(jumps) / len(jumps)
            
            buy_pressure = df.filter(pl.col('tick_direction') == 1).height
            sell_pressure = df.filter(pl.col('tick_direction') == -1).height
            total_directional = buy_pressure + sell_pressure
            order_flow_balance = abs(buy_pressure - sell_pressure) / total_directional if total_directional > 0 else 0.5
        else:
            price_impact = volatility_clustering = return_skewness = return_kurtosis = 0
            fat_tail_score = jump_frequency = order_flow_balance = 0
        
        microstructure_score = (
            (1 - min(effective_spread_std / max(effective_spread_mean, 1), 1)) * 0.25 +
            (1 - price_impact * 10) * 0.20 +
            abs(volatility_clustering) * 0.15 +
            fat_tail_score * 0.20 +
            (1 - jump_frequency * 10) * 0.10 +
            (1 - order_flow_balance) * 0.10
        )
        
        return {
            'effective_spread_mean_bps': effective_spread_mean,
            'effective_spread_std_bps': effective_spread_std,
            'price_impact': price_impact,
            'volatility_clustering': volatility_clustering,
            'return_skewness': return_skewness,
            'return_kurtosis': return_kurtosis,
            'fat_tail_score': fat_tail_score,
            'jump_frequency': jump_frequency,
            'order_flow_balance': order_flow_balance,
            'overall_score': max(microstructure_score, 0)
        }
    
    def _calculate_reliability_metrics(self, df: pl.DataFrame) -> Dict:
        """Dimension 4: Reliability & Consistency metrics"""
        
        time_gaps = df['tick_interval_us'].drop_nulls().to_numpy()
        
        if len(time_gaps) > 0:
            significant_gaps = np.sum(time_gaps > 1e6)
            gap_rate = significant_gaps / len(time_gaps)
            
            session_transitions = df.filter(
                ((pl.col('hour') == 9) & (pl.col('minute') == 30)) |
                ((pl.col('hour') == 16) & (pl.col('minute') == 0))
            ).height
            
            overnight_gaps = np.sum(time_gaps > 3600 * 1e6)
            
            hourly_counts = df.group_by('hour').count().sort('hour')
            if len(hourly_counts) > 0:
                count_std = hourly_counts['count'].std()
                count_mean = hourly_counts['count'].mean()
                consistency_score = 1 - min(count_std / max(count_mean, 1), 1)
            else:
                consistency_score = 0
            
            spread_anomalies = df.filter(
                (pl.col('spread_pips') < self.config.min_spread_pips) |
                (pl.col('spread_pips') > self.config.max_spread_pips)
            ).height
            error_rate = spread_anomalies / len(df)
        else:
            gap_rate = overnight_gaps = consistency_score = 0
            error_rate = 1
            significant_gaps = session_transitions = 0
        
        reliability_score = (
            (1 - gap_rate) * 0.30 +
            (1 - error_rate) * 0.25 +
            consistency_score * 0.25 +
            (1 - min(overnight_gaps / max(len(df), 1), 1)) * 0.20
        )
        
        return {
            'gap_rate': gap_rate,
            'significant_gaps': significant_gaps,
            'overnight_gaps': overnight_gaps,
            'consistency_score': consistency_score,
            'error_rate': error_rate,
            'session_transitions': session_transitions,
            'overall_score': reliability_score
        }
    
    def _calculate_coverage_metrics(self, df: pl.DataFrame) -> Dict:
        """Dimension 5: Coverage & Completeness metrics"""
        
        df_min = df.with_columns(
            pl.col('timestamp').dt.truncate('1m').alias('minute_ts'),
            ((pl.col('hour') * 60) + pl.col('minute')).alias('minute_of_day')
        )
        total_unique_minutes = df_min.select('minute_ts').unique().height
        
        th_min = df_min.filter(
            (pl.col('minute_of_day') >= self.config.market_open) &
            (pl.col('minute_of_day') <= self.config.market_close)
        ).select('minute_ts').unique().height
        
        ex_min = df_min.filter(
            (pl.col('minute_of_day') < self.config.market_open) |
            (pl.col('minute_of_day') > self.config.market_close)
        ).select('minute_ts').unique().height
        
        trading_hours_coverage = th_min / max(total_unique_minutes, 1)
        extended_hours_coverage = ex_min / max(total_unique_minutes, 1)
        
        weekday_coverage = df.select('weekday').unique().height / 5
        hour_coverage = df.select('hour').unique().height / 24
        
        minute_counts = df_min.group_by('minute_ts').count()
        data_density = minute_counts['count'].mean() if len(minute_counts) else 0.0
        expected_density = self.config.ticks_per_second * 60
        density_score = min(data_density / expected_density, 1) if expected_density > 0 else 0
        
        coverage_score = (
            trading_hours_coverage * 0.40 +
            extended_hours_coverage * 0.20 +
            weekday_coverage * 0.15 +
            hour_coverage * 0.10 +
            density_score * 0.15
        )
        
        return {
            'trading_hours_coverage': trading_hours_coverage,
            'extended_hours_coverage': extended_hours_coverage,
            'weekday_coverage': weekday_coverage,
            'hour_coverage': hour_coverage,
            'data_density': float(data_density),
            'density_score': density_score,
            'total_time_span_hours': (df['timestamp'].max() - df['timestamp'].min()).total_seconds() / 3600
            if len(df) else 0,
            'overall_score': coverage_score
        }
    
    def _calculate_cost_benefit_metrics(self, df: pl.DataFrame) -> Dict:
        """Dimension 6: Cost-Benefit Analysis metrics"""
        
        total_ticks = len(df)
        usable_ratio = 1.0
        
        mean_spread_pips = df['spread_pips'].mean()
        spread_efficiency = 1 / (1 + mean_spread_pips / 10) if mean_spread_pips > 0 else 0
        
        bytes_per_tick = 32
        total_data_gb = (total_ticks * bytes_per_tick) / (1024 ** 3)
        
        mean_latency = df['tick_interval_us'].mean()
        processing_efficiency = 1 / (1 + mean_latency / 1e5) if mean_latency else 0
        
        quality_adjusted_value = (1 - df['spread_pips'].mean() / 10) * 0.5 \
                                + (1 - (df['tick_interval_us'].mean() / 1e5)) * 0.5
        quality_adjusted_value = max(0.0, min(1.0, float(quality_adjusted_value)))
        
        cost_benefit_score = (
            spread_efficiency * 0.40 +
            processing_efficiency * 0.30 +
            quality_adjusted_value * 0.30
        )
        
        return {
            'total_ticks': total_ticks,
            'usable_ratio': usable_ratio,
            'mean_spread_pips': mean_spread_pips,
            'spread_efficiency': spread_efficiency,
            'total_data_gb': total_data_gb,
            'processing_efficiency': processing_efficiency,
            'quality_adjusted_value': quality_adjusted_value,
            'overall_score': cost_benefit_score
        }