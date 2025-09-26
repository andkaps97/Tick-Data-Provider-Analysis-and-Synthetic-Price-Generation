"""
Part B: Advanced Synthetic Mid-Price Construction System
========================================================
Author: Senior Quantitative Research Team
Purpose: Create optimal synthetic mid-price from multiple tick data providers
         using event-driven architecture with real-time quality assessment
"""

import numpy as np
import polars as pl
import numba as nb
from numba import jit, prange
from numba.typed import Dict as NumbaDict
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import heapq
import logging
from pathlib import Path
import json
import gc
from scipy import stats
from scipy.signal import butter, filtfilt
import warnings
import time
import pandas as pd

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class ModelConfig:
    """Configuration for synthetic mid-price model"""

    # Quality thresholds
    max_spread_pips: float = 50.0
    min_spread_pips: float = 0.1
    max_price_jump: float = 0.01  # 1% max jump
    staleness_threshold_ms: float = 1000.0  # 1 second

    # Weighting parameters
    base_quality_weight: float = 0.4
    latency_weight: float = 0.3
    spread_weight: float = 0.2
    consistency_weight: float = 0.1

    # Kalman filter parameters
    process_noise: float = 1e-6
    measurement_noise: float = 1e-4
    initial_covariance: float = 1.0

    # EMA parameters
    ema_alpha: float = 0.1
    volume_ema_alpha: float = 0.05

    # Outlier detection
    z_score_threshold: float = 3.0
    isolation_contamination: float = 0.01

    # Performance optimization
    buffer_size: int = 10000
    chunk_size: int = 100000
    n_cores: int = -1  # Use all available

    # Output
    output_dir: Path = Path("synthetic_price_results")

    def __post_init__(self):
        self.output_dir.mkdir(exist_ok=True)


# ============================================================================
# NUMBA-OPTIMIZED FUNCTIONS
# ============================================================================

@nb.jit(nopython=True, cache=True)
def calculate_weighted_price_numba(prices: np.ndarray, weights: np.ndarray) -> float:
    """Ultra-fast weighted price calculation"""
    valid_mask = ~np.isnan(prices) & ~np.isnan(weights) & (weights > 0)
    if not np.any(valid_mask):
        return np.nan

    valid_prices = prices[valid_mask]
    valid_weights = weights[valid_mask]

    if np.sum(valid_weights) == 0:
        return np.nan

    return np.sum(valid_prices * valid_weights) / np.sum(valid_weights)


@nb.jit(nopython=True, cache=True)
def detect_outlier_numba(price: float, mean: float, std: float, z_threshold: float) -> bool:
    """Fast outlier detection using z-score"""
    if std == 0:
        return False
    z_score = abs((price - mean) / std)
    return z_score > z_threshold


@nb.jit(nopython=True, cache=True)
def calculate_ema_numba(value: float, prev_ema: float, alpha: float) -> float:
    """Calculate exponential moving average"""
    if np.isnan(prev_ema):
        return value
    return alpha * value + (1 - alpha) * prev_ema


@nb.jit(nopython=True, cache=True)
def update_kalman_filter_numba(measurement: float, state: float, covariance: float,
                               process_noise: float, measurement_noise: float) -> Tuple[float, float]:
    """Numba-optimized Kalman filter update"""
    # Prediction
    predicted_state = state
    predicted_covariance = covariance + process_noise

    # Update
    kalman_gain = predicted_covariance / (predicted_covariance + measurement_noise)
    updated_state = predicted_state + kalman_gain * (measurement - predicted_state)
    updated_covariance = (1 - kalman_gain) * predicted_covariance

    return updated_state, updated_covariance


@nb.jit(nopython=True, parallel=True, cache=True)
def process_tick_batch_numba(timestamps: np.ndarray, bids: np.ndarray, asks: np.ndarray,
                             provider_ids: np.ndarray, window_size: int = 100) -> np.ndarray:
    """Process batch of ticks with parallel computation"""
    n = len(timestamps)
    features = np.zeros((n, 5))  # spread, mid, return, volatility, tick_rate

    for i in prange(n):
        # Calculate basic features
        features[i, 0] = asks[i] - bids[i]  # spread
        features[i, 1] = (asks[i] + bids[i]) / 2  # mid

        # Calculate returns
        if i > 0 and provider_ids[i] == provider_ids[i - 1]:
            features[i, 2] = (features[i, 1] - features[i - 1, 1]) / features[i - 1, 1]

        # Calculate rolling volatility
        if i >= window_size:
            window_start = max(0, i - window_size)
            returns_window = features[window_start:i, 2]
            features[i, 3] = np.std(returns_window[~np.isnan(returns_window)])

        # Calculate tick rate
        if i > 0:
            time_diff = (timestamps[i] - timestamps[i - 1]) / 1e6  # Convert to ms
            features[i, 4] = 1000 / time_diff if time_diff > 0 else 0

    return features


# ============================================================================
# PROVIDER STATE TRACKING
# ============================================================================

@dataclass
class ProviderState:
    """Track real-time state for each provider"""
    provider_id: str
    last_bid: float = np.nan
    last_ask: float = np.nan
    last_mid: float = np.nan
    last_timestamp: Optional[datetime] = None

    # Quality metrics (real-time)
    spread_ema: float = np.nan
    latency_ema: float = np.nan
    price_ema: float = np.nan
    volatility_ema: float = np.nan

    # Statistical tracking
    tick_count: int = 0
    error_count: int = 0
    outlier_count: int = 0
    total_spread: float = 0.0

    # Rolling window statistics
    price_buffer: List[float] = field(default_factory=list)
    spread_buffer: List[float] = field(default_factory=list)
    latency_buffer: List[float] = field(default_factory=list)

    # Quality score components
    quality_score: float = 1.0
    spread_quality: float = 1.0
    latency_quality: float = 1.0
    consistency_quality: float = 1.0

    # Kalman filter state
    kalman_state: float = np.nan
    kalman_covariance: float = 1.0

    def update_quality_score(self, config: ModelConfig):
        """Update composite quality score"""
        weights = np.array([
            config.base_quality_weight,
            config.spread_weight,
            config.latency_weight,
            config.consistency_weight
        ])

        scores = np.array([
            1.0 - min(self.error_count / max(self.tick_count, 1), 1.0),
            self.spread_quality,
            self.latency_quality,
            self.consistency_quality
        ])

        self.quality_score = np.sum(weights * scores) / np.sum(weights)


# ============================================================================
# SYNTHETIC PRICE MODEL
# ============================================================================

class SyntheticMidPriceModel:
    """Advanced synthetic mid-price construction with event-driven architecture"""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.provider_states = {}
        self.synthetic_prices = []
        self.event_log = []

        # Global state
        self.global_mid_ema = np.nan
        self.global_volatility = np.nan
        self.last_synthetic_price = np.nan
        self.last_synthetic_timestamp = None

        # Performance tracking
        self.total_ticks_processed = 0
        self.total_outliers_filtered = 0

        # Quality improvement tracking
        self.improvement_metrics = {
            'spread_improvement': [],
            'volatility_reduction': [],
            'gap_reduction': [],
            'noise_reduction': []
        }

    def on_tick(self, provider_id: str, timestamp: datetime, bid: float, ask: float) -> Optional[float]:
        """
        Process incoming tick and generate synthetic mid-price
        Event-driven handler for real-time tick processing
        """
        self.total_ticks_processed += 1

        # Initialize provider state if needed
        if provider_id not in self.provider_states:
            self.provider_states[provider_id] = ProviderState(provider_id)

        state = self.provider_states[provider_id]

        # 1. VALIDATION & FILTERING
        if not self._validate_tick(state, bid, ask, timestamp):
            state.error_count += 1
            return self._get_fallback_price()

        # 2. UPDATE PROVIDER STATE
        self._update_provider_state(state, bid, ask, timestamp)

        # 3. OUTLIER DETECTION
        if self._is_outlier(state, (bid + ask) / 2):
            state.outlier_count += 1
            self.total_outliers_filtered += 1
            return self._get_fallback_price()

        # 4. CALCULATE PROVIDER WEIGHTS
        weights = self._calculate_provider_weights()

        # 5. GENERATE SYNTHETIC PRICE
        synthetic_price = self._calculate_synthetic_price(weights)

        # 6. APPLY KALMAN FILTERING
        if not np.isnan(synthetic_price):
            synthetic_price = self._apply_kalman_filter(synthetic_price)

        # 7. UPDATE GLOBAL STATE
        self._update_global_state(synthetic_price, timestamp)

        # 8. LOG EVENT
        self._log_event(provider_id, timestamp, synthetic_price, weights)

        return synthetic_price

    def _validate_tick(self, state: ProviderState, bid: float, ask: float,
                       timestamp: datetime) -> bool:
        """Validate incoming tick data"""
        # Check basic validity
        if bid <= 0 or ask <= 0 or bid >= ask:
            return False

        # Check spread validity
        spread_pips = ((ask - bid) / ((ask + bid) / 2)) * 10000
        if spread_pips < self.config.min_spread_pips or spread_pips > self.config.max_spread_pips:
            return False

        # Check price jump
        if not np.isnan(state.last_mid):
            price_change = abs((bid + ask) / 2 - state.last_mid) / state.last_mid
            if price_change > self.config.max_price_jump:
                return False

        # Check staleness
        if state.last_timestamp is not None:
            time_diff = (timestamp - state.last_timestamp).total_seconds() * 1000
            if time_diff < 0:  # Backwards timestamp
                return False

        return True

    def _update_provider_state(self, state: ProviderState, bid: float, ask: float,
                               timestamp: datetime):
        """Update provider state with new tick"""
        mid = (bid + ask) / 2
        spread = ask - bid

        # Calculate latency if we have previous timestamp
        latency = np.nan
        if state.last_timestamp is not None:
            latency = (timestamp - state.last_timestamp).total_seconds() * 1000

        # Update EMAs
        state.spread_ema = calculate_ema_numba(spread, state.spread_ema, self.config.ema_alpha)
        state.price_ema = calculate_ema_numba(mid, state.price_ema, self.config.ema_alpha)

        if not np.isnan(latency):
            state.latency_ema = calculate_ema_numba(latency, state.latency_ema, self.config.ema_alpha)

        # Update buffers (maintain fixed size)
        state.price_buffer.append(mid)
        state.spread_buffer.append(spread)
        if not np.isnan(latency):
            state.latency_buffer.append(latency)

        # Maintain buffer size
        max_buffer = self.config.buffer_size
        if len(state.price_buffer) > max_buffer:
            state.price_buffer = state.price_buffer[-max_buffer:]
        if len(state.spread_buffer) > max_buffer:
            state.spread_buffer = state.spread_buffer[-max_buffer:]
        if len(state.latency_buffer) > max_buffer:
            state.latency_buffer = state.latency_buffer[-max_buffer:]

        # Update quality metrics
        self._update_quality_metrics(state)

        # Update Kalman filter
        if not np.isnan(state.kalman_state):
            state.kalman_state, state.kalman_covariance = update_kalman_filter_numba(
                mid, state.kalman_state, state.kalman_covariance,
                self.config.process_noise, self.config.measurement_noise
            )
        else:
            state.kalman_state = mid
            state.kalman_covariance = self.config.initial_covariance

        # Update state
        state.last_bid = bid
        state.last_ask = ask
        state.last_mid = mid
        state.last_timestamp = timestamp
        state.tick_count += 1
        state.total_spread += spread

    def _update_quality_metrics(self, state: ProviderState):
        """Update provider quality metrics"""
        if len(state.spread_buffer) > 10:
            # Spread quality: lower and more consistent spreads are better
            mean_spread = np.mean(state.spread_buffer[-100:])
            std_spread = np.std(state.spread_buffer[-100:])
            state.spread_quality = 1 / (1 + mean_spread * 10 + std_spread * 5)

        if len(state.latency_buffer) > 10:
            # Latency quality: lower and more consistent latency is better
            mean_latency = np.mean(state.latency_buffer[-100:])
            std_latency = np.std(state.latency_buffer[-100:])
            state.latency_quality = 1 / (1 + mean_latency / 100 + std_latency / 50)

        if len(state.price_buffer) > 10:
            # Consistency quality: smoother prices are better
            prices = np.array(state.price_buffer[-100:])
            returns = np.diff(prices) / prices[:-1]
            volatility = np.std(returns)
            state.consistency_quality = 1 / (1 + volatility * 100)

        # Update composite quality score
        state.update_quality_score(self.config)

    def _is_outlier(self, state: ProviderState, price: float) -> bool:
        """Detect if price is an outlier"""
        if len(state.price_buffer) < 20:
            return False

        recent_prices = np.array(state.price_buffer[-50:])
        mean = np.mean(recent_prices)
        std = np.std(recent_prices)

        return detect_outlier_numba(price, mean, std, self.config.z_score_threshold)

    def _calculate_provider_weights(self) -> Dict[str, float]:
        """Calculate dynamic weights for each provider"""
        weights = {}
        total_quality = 0

        for provider_id, state in self.provider_states.items():
            # Skip if no recent data
            if state.last_timestamp is None:
                weights[provider_id] = 0
                continue

            # Check staleness
            if self.last_synthetic_timestamp is not None:
                staleness = (self.last_synthetic_timestamp - state.last_timestamp).total_seconds() * 1000
                if staleness > self.config.staleness_threshold_ms:
                    weights[provider_id] = 0
                    continue

            # Calculate weight based on quality score
            weight = state.quality_score ** 2  # Square to emphasize quality differences
            weights[provider_id] = weight
            total_quality += weight

        # Normalize weights
        if total_quality > 0:
            for provider_id in weights:
                weights[provider_id] /= total_quality

        return weights

    def _calculate_synthetic_price(self, weights: Dict[str, float]) -> float:
        """Calculate synthetic price from weighted providers"""
        prices = []
        weight_values = []

        for provider_id, weight in weights.items():
            if weight > 0:
                state = self.provider_states[provider_id]
                # Use Kalman-filtered price for smoothing
                price = state.kalman_state if not np.isnan(state.kalman_state) else state.last_mid
                if not np.isnan(price):
                    prices.append(price)
                    weight_values.append(weight)

        if not prices:
            return np.nan

        # Calculate weighted price
        prices_array = np.array(prices)
        weights_array = np.array(weight_values)

        return calculate_weighted_price_numba(prices_array, weights_array)

    def _apply_kalman_filter(self, price: float) -> float:
        """Apply global Kalman filter to synthetic price"""
        if np.isnan(self.last_synthetic_price):
            self.last_synthetic_price = price
            return price

        # Simple Kalman update
        filtered_price, _ = update_kalman_filter_numba(
            price, self.last_synthetic_price, 1.0,
            self.config.process_noise * 10,  # Higher process noise for synthetic
            self.config.measurement_noise
        )

        return filtered_price

    def _update_global_state(self, synthetic_price: float, timestamp: datetime):
        """Update global model state"""
        if not np.isnan(synthetic_price):
            self.global_mid_ema = calculate_ema_numba(
                synthetic_price, self.global_mid_ema, self.config.ema_alpha
            )

            self.last_synthetic_price = synthetic_price
            self.last_synthetic_timestamp = timestamp

            # Store synthetic price
            self.synthetic_prices.append({
                'timestamp': timestamp,
                'price': synthetic_price,
                'ema': self.global_mid_ema
            })

    def _get_fallback_price(self) -> Optional[float]:
        """Get fallback price when current tick is invalid"""
        # Try to use last synthetic price
        if not np.isnan(self.last_synthetic_price):
            return self.last_synthetic_price

        # Try to use best provider's last price
        best_provider = max(
            self.provider_states.values(),
            key=lambda s: s.quality_score if s.tick_count > 0 else -1,
            default=None
        )

        if best_provider and not np.isnan(best_provider.last_mid):
            return best_provider.last_mid

        return None

    def _log_event(self, provider_id: str, timestamp: datetime,
                   synthetic_price: float, weights: Dict[str, float]):
        """Log event for analysis"""
        self.event_log.append({
            'timestamp': timestamp,
            'provider': provider_id,
            'synthetic_price': synthetic_price,
            'weights': weights.copy(),
            'total_ticks': self.total_ticks_processed,
            'outliers_filtered': self.total_outliers_filtered
        })


# ============================================================================
# BACKTESTING ENGINE
# ============================================================================

class BacktestingEngine:
    """Comprehensive backtesting for synthetic price model"""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.model = SyntheticMidPriceModel(config)
        self.original_metrics = {}
        self.synthetic_metrics = {}

    def run_backtest(self, provider_data: Dict[str, pl.DataFrame]) -> Dict:
        """Run complete backtest on historical data"""
        logger.info("Starting backtest with event-driven simulation")

        # Merge and sort all ticks chronologically
        all_ticks = self._prepare_tick_stream(provider_data)

        # Process ticks through model
        logger.info(f"Processing {len(all_ticks):,} ticks")
        synthetic_data = self._process_tick_stream(all_ticks)

        # Calculate metrics
        logger.info("Calculating performance metrics")
        results = self._calculate_comparison_metrics(provider_data, synthetic_data)

        # Generate improvement report
        improvements = self._calculate_improvements(results)

        return {
            'synthetic_data': synthetic_data,
            'original_metrics': self.original_metrics,
            'synthetic_metrics': self.synthetic_metrics,
            'improvements': improvements,
            'model_stats': self._get_model_statistics()
        }

    def _prepare_tick_stream(self, provider_data: Dict[str, pl.DataFrame]) -> pl.DataFrame:
        """Merge all provider data into chronological tick stream"""
        dfs = []

        for provider_id, df in provider_data.items():
            df_with_provider = df.with_columns(
                pl.lit(provider_id).alias('provider_id')
            )
            dfs.append(df_with_provider)

        # Concatenate and sort
        all_ticks = pl.concat(dfs)
        all_ticks = all_ticks.sort('timestamp')

        # Add event index
        all_ticks = all_ticks.with_columns(
            pl.arange(0, len(all_ticks)).alias('event_idx')
        )

        return all_ticks

    def _process_tick_stream(self, all_ticks: pl.DataFrame) -> pl.DataFrame:
        """Process tick stream through model"""
        synthetic_prices = []

        # Process in chunks for memory efficiency
        chunk_size = self.config.chunk_size
        n_chunks = (len(all_ticks) + chunk_size - 1) // chunk_size

        for chunk_idx in range(n_chunks):
            start_idx = chunk_idx * chunk_size
            end_idx = min((chunk_idx + 1) * chunk_size, len(all_ticks))

            chunk = all_ticks[start_idx:end_idx]

            # Process each tick
            for row in chunk.iter_rows(named=True):
                synthetic_price = self.model.on_tick(
                    row['provider_id'],
                    row['timestamp'],
                    row['bid'],
                    row['ask']
                )

                if synthetic_price is not None:
                    synthetic_prices.append({
                        'timestamp': row['timestamp'],
                        'synthetic_mid': synthetic_price,
                        'original_bid': row['bid'],
                        'original_ask': row['ask'],
                        'provider': row['provider_id']
                    })

            # Log progress
            if (chunk_idx + 1) % 10 == 0:
                progress = (chunk_idx + 1) / n_chunks * 100
                logger.info(f"Processing progress: {progress:.1f}%")

        return pl.DataFrame(synthetic_prices)

    def _calculate_comparison_metrics(self, provider_data: Dict[str, pl.DataFrame],
                                      synthetic_data: pl.DataFrame) -> Dict:
        """Calculate comprehensive comparison metrics"""

        # Original metrics (best provider)
        for provider_id, df in provider_data.items():
            df = df.with_columns([
                ((pl.col('bid') + pl.col('ask')) / 2).alias('mid'),
                (pl.col('ask') - pl.col('bid')).alias('spread')
            ])

            self.original_metrics[provider_id] = {
                'spread_mean': df['spread'].mean(),
                'spread_std': df['spread'].std(),
                'mid_volatility': df['mid'].std(),
                'tick_count': len(df)
            }

        # Synthetic metrics
        if len(synthetic_data) > 0:
            synthetic_data = synthetic_data.with_columns([
                (pl.col('original_ask') - pl.col('original_bid')).alias('original_spread'),
                pl.col('synthetic_mid').diff().alias('price_change')
            ])

            self.synthetic_metrics = {
                'spread_improvement': 0,  # Synthetic doesn't have spread
                'volatility': synthetic_data['synthetic_mid'].std(),
                'smoothness': synthetic_data['price_change'].std(),
                'tick_count': len(synthetic_data),
                'outliers_filtered': self.model.total_outliers_filtered
            }

        return {
            'original': self.original_metrics,
            'synthetic': self.synthetic_metrics
        }

    def _calculate_improvements(self, results: Dict) -> Dict:
        """Calculate improvement metrics"""
        improvements = {}

        # Find best original provider
        best_provider = min(
            self.original_metrics.items(),
            key=lambda x: x[1]['spread_mean'] + x[1]['mid_volatility']
        )

        best_metrics = best_provider[1]

        # Calculate improvements
        if self.synthetic_metrics:
            # Volatility reduction
            vol_reduction = (best_metrics['mid_volatility'] - self.synthetic_metrics['volatility']) / best_metrics[
                'mid_volatility'] * 100
            improvements['volatility_reduction_pct'] = max(0, vol_reduction)

            # Effective spread (synthetic has no spread)
            improvements['spread_elimination'] = best_metrics['spread_mean']

            # Noise reduction (measured by smoothness)
            if 'smoothness' in self.synthetic_metrics:
                improvements['noise_reduction'] = 1 - (
                            self.synthetic_metrics['smoothness'] / best_metrics['mid_volatility'])

            # Outlier filtering effectiveness
            improvements['outliers_filtered'] = self.synthetic_metrics['outliers_filtered']
            improvements['outlier_rate'] = self.synthetic_metrics['outliers_filtered'] / max(
                self.model.total_ticks_processed, 1)

        return improvements

    def _get_model_statistics(self) -> Dict:
        """Get model performance statistics"""
        return {
            'total_ticks_processed': self.model.total_ticks_processed,
            'total_outliers_filtered': self.model.total_outliers_filtered,
            'providers_tracked': len(self.model.provider_states),
            'synthetic_prices_generated': len(self.model.synthetic_prices),
            'average_provider_quality': np.mean([
                s.quality_score for s in self.model.provider_states.values()
            ]) if self.model.provider_states else 0
        }


# ============================================================================
# ADVANCED VISUALIZATIONS
# ============================================================================

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class SyntheticPriceVisualizer:
    """Create comprehensive visualizations for synthetic price analysis"""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(exist_ok=True)
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")

    def create_comparison_report(self, backtest_results: Dict, provider_data: Dict[str, pl.DataFrame]):
        """Generate complete visual comparison report"""

        # 1. Price Series Comparison
        self._plot_price_comparison(backtest_results, provider_data)

        # 2. Quality Metrics Dashboard
        self._create_quality_dashboard(backtest_results)

        # 3. Improvement Analysis
        self._plot_improvement_analysis(backtest_results)

        # 4. Provider Weights Evolution
        self._plot_weights_evolution(backtest_results)

        logger.info(f"Visualizations saved to {self.output_dir}")

    def _plot_price_comparison(self, results: Dict, provider_data: Dict[str, pl.DataFrame]):
        """Plot original vs synthetic price series"""
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=('Price Series Comparison', 'Spread Analysis', 'Volatility Comparison'),
            vertical_spacing=0.1
        )

        # Prepare synthetic data
        synthetic_df = results['synthetic_data']

        # Sample for visualization (too many points will crash plotly)
        sample_size = min(10000, len(synthetic_df))
        sample_indices = np.linspace(0, len(synthetic_df) - 1, sample_size, dtype=int)

        # Plot synthetic price
        fig.add_trace(
            go.Scatter(
                x=synthetic_df['timestamp'][sample_indices],
                y=synthetic_df['synthetic_mid'][sample_indices],
                name='Synthetic Mid',
                line=dict(color='red', width=2),
                opacity=0.8
            ),
            row=1, col=1
        )

        # Plot original prices (sampled)
        colors = ['blue', 'green', 'orange']
        for idx, (provider_id, df) in enumerate(provider_data.items()):
            df = df.with_columns(((pl.col('bid') + pl.col('ask')) / 2).alias('mid'))

            # Sample data
            provider_sample = min(5000, len(df))
            provider_indices = np.linspace(0, len(df) - 1, provider_sample, dtype=int)

            fig.add_trace(
                go.Scatter(
                    x=df['timestamp'][provider_indices],
                    y=df['mid'][provider_indices],
                    name=f'{provider_id} Mid',
                    line=dict(color=colors[idx % len(colors)], width=1),
                    opacity=0.5
                ),
                row=1, col=1
            )

        # Spread comparison
        for idx, (provider_id, df) in enumerate(provider_data.items()):
            df = df.with_columns((pl.col('ask') - pl.col('bid')).alias('spread'))

            # Calculate rolling mean spread
            spread_ma = df.select([
                pl.col('timestamp'),
                pl.col('spread').rolling_mean(window_size=100, min_periods=10).alias('spread_ma')
            ])

            provider_sample = min(5000, len(spread_ma))
            provider_indices = np.linspace(0, len(spread_ma) - 1, provider_sample, dtype=int)

            fig.add_trace(
                go.Scatter(
                    x=spread_ma['timestamp'][provider_indices],
                    y=spread_ma['spread_ma'][provider_indices] * 10000,  # Convert to pips
                    name=f'{provider_id} Spread',
                    line=dict(color=colors[idx % len(colors)])
                ),
                row=2, col=1
            )

        # Volatility comparison (rolling standard deviation)
        window = 1000

        # Synthetic volatility
        synthetic_returns = np.diff(synthetic_df['synthetic_mid']) / synthetic_df['synthetic_mid'][:-1]
        synthetic_vol = pd.Series(synthetic_returns).rolling(window).std()

        vol_sample = min(5000, len(synthetic_vol))
        vol_indices = np.linspace(window, len(synthetic_vol) - 1, vol_sample, dtype=int)

        fig.add_trace(
            go.Scatter(
                x=synthetic_df['timestamp'][vol_indices],
                y=synthetic_vol.iloc[vol_indices] * 100,  # Convert to percentage
                name='Synthetic Volatility',
                line=dict(color='red', width=2)
            ),
            row=3, col=1
        )

        fig.update_layout(height=900, title_text="Synthetic vs Original Price Analysis")
        fig.update_xaxes(title_text="Time", row=3, col=1)
        fig.update_yaxes(title_text="Price", row=1, col=1)
        fig.update_yaxes(title_text="Spread (pips)", row=2, col=1)
        fig.update_yaxes(title_text="Volatility (%)", row=3, col=1)

        fig.write_html(self.output_dir / "price_comparison.html")

    def _create_quality_dashboard(self, results: Dict):
        """Create quality metrics dashboard"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Synthetic Price Quality Metrics', fontsize=16)

        # Metric improvements
        improvements = results['improvements']

        # Volatility reduction
        ax = axes[0, 0]
        categories = ['Original Best', 'Synthetic']

        if results['original_metrics']:
            best_vol = min(m['mid_volatility'] for m in results['original_metrics'].values())
            synthetic_vol = results['synthetic_metrics'].get('volatility', best_vol)

            ax.bar(categories, [best_vol, synthetic_vol], color=['blue', 'red'])
            ax.set_title('Volatility Comparison')
            ax.set_ylabel('Volatility')

            # Add improvement percentage
            if 'volatility_reduction_pct' in improvements:
                ax.text(1, synthetic_vol * 1.05,
                        f"-{improvements['volatility_reduction_pct']:.1f}%",
                        ha='center', fontweight='bold')

        # Outlier filtering
        ax = axes[0, 1]
        outlier_data = [
            results['model_stats']['total_ticks_processed'],
            results['model_stats']['total_outliers_filtered']
        ]
        ax.pie(outlier_data, labels=['Clean Ticks', 'Outliers Filtered'],
               autopct='%1.1f%%', colors=['green', 'red'])
        ax.set_title('Outlier Filtering Effectiveness')

        # Provider quality scores
        ax = axes[1, 0]
        model = SyntheticMidPriceModel(ModelConfig())  # Get from results if stored
        if results.get('model_states'):
            providers = []
            quality_scores = []
            for provider_id, state in results['model_states'].items():
                providers.append(provider_id)
                quality_scores.append(state.quality_score)

            ax.bar(providers, quality_scores, color='teal')
            ax.set_title('Provider Quality Scores')
            ax.set_ylabel('Quality Score')
            ax.set_ylim(0, 1)

        # Improvement summary
        ax = axes[1, 1]
        if improvements:
            metrics = list(improvements.keys())[:4]  # Top 4 improvements
            values = [improvements[m] if isinstance(improvements[m], (int, float)) else 0
                      for m in metrics]

            ax.barh(metrics, values, color='purple')
            ax.set_title('Key Improvements')
            ax.set_xlabel('Improvement Value')

        plt.tight_layout()
        plt.savefig(self.output_dir / "quality_dashboard.png", dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_improvement_analysis(self, results: Dict):
        """Plot detailed improvement analysis"""
        improvements = results['improvements']

        if not improvements:
            return

        fig = go.Figure()

        # Create waterfall chart for improvements
        measures = []
        values = []

        for key, value in improvements.items():
            if isinstance(value, (int, float)):
                measures.append("relative")
                values.append(value)

        fig.add_trace(go.Waterfall(
            name="Improvements",
            orientation="v",
            measure=measures,
            x=list(improvements.keys()),
            y=values,
            text=[f"{v:.2f}" for v in values],
            textposition="outside",
            connector={"line": {"color": "rgb(63, 63, 63)"}}
        ))

        fig.update_layout(
            title="Synthetic Price Improvements Analysis",
            showlegend=False,
            height=500
        )

        fig.write_html(self.output_dir / "improvements_analysis.html")

    def _plot_weights_evolution(self, results: Dict):
        """Plot provider weights evolution over time"""
        # This would require storing weight history in the model
        # For now, create a summary visualization

        fig = plt.figure(figsize=(12, 6))

        # Get sample of weights from event log (if available)
        # This is a placeholder - actual implementation would track weights over time

        plt.title("Provider Weight Evolution (Conceptual)")
        plt.xlabel("Time")
        plt.ylabel("Weight")
        plt.legend()

        plt.tight_layout()
        plt.savefig(self.output_dir / "weights_evolution.png", dpi=300, bbox_inches='tight')
        plt.close()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def run_part_b_analysis(provider_files: Dict[str, Union[str, Path]],
                        part_a_metrics_path: Optional[Path] = None):
    """
    Main execution function for Part B analysis

    Args:
        provider_files: Dictionary of provider IDs to file paths
        part_a_metrics_path: Path to Part A metrics for comparison
    """
    logger.info("=" * 70)
    logger.info("PART B: SYNTHETIC MID-PRICE CONSTRUCTION")
    logger.info("=" * 70)

    # Load configuration
    config = ModelConfig(
        full_analysis=True,
        output_dir=Path("synthetic_price_results")
    )

    # Load provider data
    logger.info("Loading provider data...")
    provider_data = {}

    for provider_id, file_path in provider_files.items():
        df = pl.read_parquet(
            file_path,
            columns=['timestamp', 'bid', 'ask'],
            use_pyarrow=True
        )

        # Sample if needed for testing
        if not config.full_analysis and len(df) > 1_000_000:
            df = df.tail(1_000_000)  # Use last 1M records

        provider_data[provider_id] = df
        logger.info(f"Loaded {len(df):,} records for {provider_id}")

    # Initialize backtesting engine
    logger.info("Initializing backtesting engine...")
    backtester = BacktestingEngine(config)

    # Run backtest
    logger.info("Running event-driven backtest...")
    backtest_results = backtester.run_backtest(provider_data)

    # Create visualizations
    logger.info("Generating visualizations...")
    visualizer = SyntheticPriceVisualizer(config.output_dir)
    visualizer.create_comparison_report(backtest_results, provider_data)

    # Load Part A metrics for comparison if available
    if part_a_metrics_path and part_a_metrics_path.exists():
        with open(part_a_metrics_path, 'r') as f:
            part_a_metrics = json.load(f)

        # Compare with Part A
        logger.info("\n" + "=" * 50)
        logger.info("COMPARISON WITH PART A METRICS")
        logger.info("=" * 50)

        _print_comparison(backtest_results, part_a_metrics)

    # Save results
    _save_results(backtest_results, config.output_dir)

    # Print summary
    _print_summary(backtest_results)

    logger.info(f"\n✅ Part B analysis complete. Results saved to {config.output_dir}")

    return backtest_results


def _print_comparison(backtest_results: Dict, part_a_metrics: Dict):
    """Print comparison with Part A metrics"""
    improvements = backtest_results['improvements']

    print("\n📊 IMPROVEMENT METRICS")
    print("-" * 40)

    if improvements:
        for metric, value in improvements.items():
            if isinstance(value, (int, float)):
                print(f"{metric:30}: {value:>10.4f}")

    print("\n📈 MODEL PERFORMANCE")
    print("-" * 40)
    stats = backtest_results['model_stats']
    print(f"Total Ticks Processed:        {stats['total_ticks_processed']:>10,}")
    print(f"Outliers Filtered:            {stats['total_outliers_filtered']:>10,}")
    print(f"Synthetic Prices Generated:   {stats['synthetic_prices_generated']:>10,}")
    print(f"Average Provider Quality:     {stats['average_provider_quality']:>10.4f}")


def _save_results(results: Dict, output_dir: Path):
    """Save analysis results"""
    # Save metrics
    metrics_path = output_dir / 'part_b_metrics.json'

    save_data = {
        'synthetic_metrics': results['synthetic_metrics'],
        'improvements': results['improvements'],
        'model_stats': results['model_stats'],
        'original_metrics': results['original_metrics']
    }

    with open(metrics_path, 'w') as f:
        json.dump(save_data, f, indent=2, default=str)

    # Save synthetic price series (sampled)
    synthetic_df = results['synthetic_data']
    if len(synthetic_df) > 0:
        # Save sample for inspection
        sample_size = min(100000, len(synthetic_df))
        sample = synthetic_df.sample(n=sample_size)
        sample.write_parquet(output_dir / 'synthetic_prices_sample.parquet')

    logger.info(f"Results saved to {output_dir}")


def _print_summary(results: Dict):
    """Print analysis summary"""
    print("\n" + "=" * 70)
    print("SYNTHETIC MID-PRICE CONSTRUCTION SUMMARY")
    print("=" * 70)

    improvements = results['improvements']

    print("\n🎯 KEY ACHIEVEMENTS")
    print("-" * 40)

    if 'volatility_reduction_pct' in improvements:
        print(f"✓ Volatility Reduction:       {improvements['volatility_reduction_pct']:.2f}%")

    if 'spread_elimination' in improvements:
        print(f"✓ Spread Elimination:          {improvements['spread_elimination']:.6f}")

    if 'noise_reduction' in improvements:
        print(f"✓ Noise Reduction Factor:      {improvements['noise_reduction']:.4f}")

    if 'outlier_rate' in improvements:
        print(f"✓ Outlier Filtering Rate:      {improvements['outlier_rate'] * 100:.2f}%")

    print("\n📊 SYNTHETIC PRICE CHARACTERISTICS")
    print("-" * 40)

    synthetic = results['synthetic_metrics']
    print(f"Volatility:                    {synthetic.get('volatility', 0):.6f}")
    print(f"Smoothness:                    {synthetic.get('smoothness', 0):.6f}")
    print(f"Tick Count:                    {synthetic.get('tick_count', 0):,}")

    print("\n" + "=" * 70)


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    # Define provider files (update paths as needed)
    provider_files = {
        'Provider_A': '0.parquet',
        'Provider_B': '1.parquet',
        'Provider_C': '2.parquet'
    }

    # Path to Part A metrics (optional)
    part_a_metrics_path = Path('tick_analysis_results/part_a_detailed_metrics.json')

    # Run Part B analysis
    results = run_part_b_analysis(provider_files, part_a_metrics_path)

    # Clean up memory
    gc.collect()