"""
IMPROVED synthetic_model.py - Advanced Event-Driven Model
==========================================================
Replace your existing synthetic_model.py with this enhanced version
"""

import numpy as np
import polars as pl
import numba as nb
from numba import jit, float64, int64, boolean
import time
from datetime import datetime
from typing import Dict, Optional, Tuple
import logging
from scipy import signal
from collections import deque

logger = logging.getLogger(__name__)


# ============================================================================
# ADVANCED NUMBA-OPTIMIZED EVENT-DRIVEN PROCESSING
# ============================================================================

@nb.jit(nopython=True, cache=True)
def adaptive_kalman_filter(
        measurement: float64,
        state: float64,
        covariance: float64,
        dt: float64,
        innovation_threshold: float64 = 10.0
) -> Tuple[float64, float64, boolean]:
    """
    Advanced Adaptive Kalman Filter with outlier detection
    """
    # Adaptive process noise based on time delta
    process_noise = 1e-7 * (1 + dt * 10)  # Increase noise for larger gaps

    # Adaptive measurement noise based on innovation
    innovation = measurement - state
    innovation_magnitude = abs(innovation)

    # Detect outliers
    is_outlier = False
    if innovation_magnitude > innovation_threshold * np.sqrt(covariance):
        is_outlier = True
        # Increase measurement noise for outliers
        measurement_noise = 1e-5
    else:
        measurement_noise = 1e-7

    # Prediction step
    covariance += process_noise * dt

    # Update step
    kalman_gain = covariance / (covariance + measurement_noise)

    # Limit the update for outliers
    if is_outlier:
        kalman_gain *= 0.9  # Reduce influence of outliers

    new_state = state + kalman_gain * innovation
    new_covariance = covariance * (1 - kalman_gain)

    return new_state, new_covariance, is_outlier


@nb.jit(nopython=True, cache=True)
def calculate_advanced_weights(
        staleness: float64,
        quality: float64,
        spread: float64,
        volatility: float64,
        reliability: float64
) -> float64:
    """
    Advanced weight calculation considering multiple factors
    """
    # Staleness weight with softer decay
    staleness_weight = np.exp(-staleness * 0.5)  # Slower decay

    # Quality weight
    quality_weight = quality

    # Spread weight (prefer tighter spreads)
    spread_weight = np.exp(-spread * 100)  # Normalized spread penalty

    # Volatility weight (prefer stable providers)
    volatility_weight = np.exp(-volatility * 10) if volatility > 0 else 1.0

    # Reliability weight (based on historical performance)
    reliability_weight = reliability

    # Combined weight with different importance factors
    total_weight = (
            staleness_weight * 0.3 +
            quality_weight * 0.25 +
            spread_weight * 0.15 +
            volatility_weight * 0.15 +
            reliability_weight * 0.15
    )

    return total_weight


@nb.jit(nopython=True, cache=True)
def process_events_advanced_numba(
        timestamps: np.ndarray,
        provider_ids: np.ndarray,
        bids: np.ndarray,
        asks: np.ndarray,
        provider_qualities: np.ndarray,
        n_providers: int
) -> Tuple[np.ndarray, np.ndarray, int, int, int]:
    """
    Advanced event-driven processing with improved features
    """
    n_events = len(timestamps)

    # Output arrays
    synthetic_prices = np.full(n_events, np.nan, dtype=float64)
    has_synthetic = np.zeros(n_events, dtype=boolean)

    # Provider state arrays
    provider_last_mid = np.full(n_providers, np.nan, dtype=float64)
    provider_last_spread = np.full(n_providers, 0.009, dtype=float64)
    provider_last_time = np.zeros(n_providers, dtype=int64)
    provider_initialized = np.zeros(n_providers, dtype=boolean)

    # Kalman filter states
    kf_states = np.zeros(n_providers, dtype=float64)
    kf_covs = np.ones(n_providers, dtype=float64)

    # Provider statistics
    provider_tick_count = np.zeros(n_providers, dtype=int64)
    provider_outlier_count = np.zeros(n_providers, dtype=int64)
    provider_sum_squared_returns = np.zeros(n_providers, dtype=float64)
    provider_reliability = np.ones(n_providers, dtype=float64)  # Start with full reliability

    # Rolling windows for advanced metrics
    window_size = 100
    price_windows = np.zeros((n_providers, window_size), dtype=float64)
    window_positions = np.zeros(n_providers, dtype=int64)
    window_counts = np.zeros(n_providers, dtype=int64)

    # Global statistics
    synthetic_count = 0
    total_outliers = 0
    gaps_filled = 0
    last_synthetic_time = 0
    reliability_scores = np.zeros(n_events, dtype=float64)


    # Process each event sequentially
    for i in range(n_events):
        current_time = timestamps[i]
        provider = provider_ids[i]
        bid = bids[i]
        ask = asks[i]

        # Validate tick
        if bid <= 0 or ask <= 0 or ask <= bid:
            continue

        mid_price = (bid + ask) / 2.0
        spread = ask - bid




        # Calculate time delta
        dt = 0.001  # Default 1ms
        if provider_initialized[provider] and provider_last_time[provider] > 0:
            dt = (current_time - provider_last_time[provider]) / 1e9
            dt = min(max(dt, 0.0001), 100.0)  # Clamp between 0.1ms and 100s

        # Apply adaptive Kalman filter
        if provider_initialized[provider]:
            # Calculate innovation threshold based on volatility
            window_data = price_windows[provider, :window_counts[provider]]
            if window_counts[provider] > 10:
                price_std = np.std(window_data)
                innovation_threshold = 3.0 * max(price_std, 0.001)
            else:
                innovation_threshold = 0.03  # Default 1% threshold

            # Update Kalman filter
            filtered_price, new_cov, is_outlier = adaptive_kalman_filter(
                mid_price,
                kf_states[provider],
                kf_covs[provider],
                dt,
                innovation_threshold
            )

            kf_states[provider] = filtered_price
            kf_covs[provider] = new_cov

            if is_outlier:
                provider_outlier_count[provider] += 1
                total_outliers += 1
                # Reduce reliability for providers with many outliers
                provider_reliability[provider] *= 0.99
        else:
            # Initialize
            kf_states[provider] = mid_price
            kf_covs[provider] = 0.0001  # Start with low uncertainty
            provider_initialized[provider] = True
            filtered_price = mid_price

        # Update rolling window
        window_pos = window_positions[provider] % window_size
        price_windows[provider, window_pos] = filtered_price
        window_positions[provider] += 1
        window_counts[provider] = min(window_counts[provider] + 1, window_size)

        # Calculate volatility for this provider
        if window_counts[provider] > 2:
            recent_prices = price_windows[provider, :window_counts[provider]]
            returns = np.diff(recent_prices) / recent_prices[:-1]
            volatility = np.std(returns) if len(returns) > 0 else 0.0
        else:
            volatility = 0.0

        # Update provider state
        provider_last_mid[provider] = filtered_price
        provider_last_spread[provider] = spread
        provider_last_time[provider] = current_time
        provider_tick_count[provider] += 1

        # Update reliability based on consistency
        if provider_tick_count[provider] > 10:
            outlier_rate = provider_outlier_count[provider] / provider_tick_count[provider]
            provider_reliability[provider] = 1.0 - min(outlier_rate * 2, 0.5)

        # GENERATE SYNTHETIC PRICE
        # More sophisticated aggregation
        active_providers = 0
        weighted_sum = 0.0
        weight_sum = 0.0
        confidence_sum = 0.0

        for p in range(n_providers):
            if not provider_initialized[p]:
                continue

            if np.isnan(provider_last_mid[p]):
                continue

            # Calculate reliability score for this tick
            if active_providers >= 1 and weight_sum > 0.001:
                synthetic_prices[i] = weighted_sum / weight_sum
                has_synthetic[i] = True
                synthetic_count += 1

                # Calculate reliability score (higher when more providers agree)
                reliability_scores[i] = min(1.0, active_providers / n_providers * 1.5)

                # Check if we're filling a gap
                if last_synthetic_time > 0:
                    gap_duration = (current_time - last_synthetic_time) / 1e9
                    if gap_duration > 0.5:  # More than 500ms gap
                        gaps_filled += 1
                        # Penalize reliability for large gaps
                        reliability_scores[i] *= 0.9

                last_synthetic_time = current_time
            else:
                # No synthetic price generated
                reliability_scores[i] = 0.0


            # Calculate staleness
            time_diff = current_time - provider_last_time[p]
            staleness = time_diff / 1e9  # Convert to seconds

            # MORE LENIENT: Accept data up to 60 seconds old
            if staleness > 60.0:
                continue

            # Calculate provider volatility
            if window_counts[p] > 2:
                p_prices = price_windows[p, :window_counts[p]]
                p_returns = np.diff(p_prices) / p_prices[:-1]
                p_volatility = np.std(p_returns) if len(p_returns) > 0 else 0.0
            else:
                p_volatility = 0.0

            # Calculate advanced weight
            weight = calculate_advanced_weights(
                staleness,
                provider_qualities[p],
                provider_last_spread[p],
                p_volatility,
                provider_reliability[p]
            )

            # Add to weighted sum
            weighted_sum += provider_last_mid[p] * weight
            weight_sum += weight
            confidence_sum += provider_reliability[p]
            active_providers += 1


        # RELAXED REQUIREMENTS: Only need 1 provider with any positive weight
        if active_providers >= 1 and weight_sum > 0.001:
            synthetic_prices[i] = weighted_sum / weight_sum
            has_synthetic[i] = True
            synthetic_count += 1

            # Check if we're filling a gap
            if last_synthetic_time > 0:
                gap_duration = (current_time - last_synthetic_time) / 1e9
                if gap_duration > 0.5:  # More than 500ms gap
                    gaps_filled += 1

            last_synthetic_time = current_time

    return synthetic_prices, has_synthetic, total_outliers, gaps_filled, synthetic_count


# ============================================================================
# ENHANCED SYNTHETIC MODEL CLASS
# ============================================================================

class EnhancedSyntheticModel:
    """
    Enhanced event-driven synthetic model with advanced features
    """

    def __init__(self, n_providers: int = 3, config=None):
        self.n_providers = n_providers
        self.config = config
        self.provider_qualities = np.ones(n_providers, dtype=np.float64)

        # Additional features
        self.enable_outlier_detection = True
        self.enable_gap_filling = True
        self.enable_adaptive_weights = True

    def update_provider_quality(self, provider_id: int, quality: float):
        """Update provider quality score"""
        self.provider_qualities[provider_id] = np.clip(quality, 0.1, 1.0)

    # Add this method to the EnhancedSyntheticModel class
    def fill_small_gaps(self, synthetic_prices, timestamps, max_gap_seconds=1.0):
        """
        Fill small gaps in synthetic prices to improve continuity
        """
        filled_prices = synthetic_prices.copy()
        last_valid_price = None
        last_valid_time = None

        for i in range(len(synthetic_prices)):
            if not np.isnan(synthetic_prices[i]):
                last_valid_price = synthetic_prices[i]
                last_valid_time = timestamps[i]
            elif last_valid_price is not None:
                # Check if gap is small enough to fill
                gap_seconds = (timestamps[i] - last_valid_time) / 1e9
                if gap_seconds <= max_gap_seconds:
                    filled_prices[i] = last_valid_price

        return filled_prices

    # Add this function to the class or module
    def calculate_avg_gap_duration(self, timestamps, has_synthetic):
        """Calculate average duration between synthetic prices"""
        synthetic_times = timestamps[has_synthetic]
        if len(synthetic_times) < 2:
            return 0.0

        gaps = np.diff(synthetic_times) / 1e9  # Convert to seconds
        return np.mean(gaps) if len(gaps) > 0 else 0.0

    def process_events(self, events_df: pl.DataFrame) -> pl.DataFrame:
        """
        Process events with enhanced features
        """
        # Add validation for empty DataFrame
        if events_df.is_empty():
            logger.warning("Empty events DataFrame provided")
            return pl.DataFrame({
                'timestamp': [datetime.now()],
                'synthetic_mid': [0.0],
                'provider_id': [0]
            })

        # Add validation for required columns
        required_columns = ['timestamp', 'bid', 'ask', 'provider_id']
        for col in required_columns:
            if col not in events_df.columns:
                raise ValueError(f"Missing required column: {col}")

        logger.info(f"Processing {len(events_df):,} events with enhanced model")
        start_time = time.time()

        # Convert timestamps properly
        timestamps = events_df['timestamp'].to_numpy()

        # Handle different timestamp formats
        # Replace the timestamp conversion section with this improved version
        if hasattr(timestamps, 'dtype'):
            if np.issubdtype(timestamps.dtype, np.datetime64):
                # Convert datetime64 to nanoseconds
                timestamps = timestamps.astype('datetime64[ns]').astype(np.int64)
            elif timestamps.dtype == np.dtype('O'):
                # Handle Python datetime objects
                timestamps = np.array([
                    int(t.timestamp() * 1e9) if hasattr(t, 'timestamp') else int(t)
                    for t in timestamps
                ], dtype=np.int64)
            else:
                # Handle numeric timestamps (detect unit)
                if timestamps.max() < 1e12:  # Likely seconds
                    timestamps = (timestamps * 1e9).astype(np.int64)
                elif timestamps.max() < 1e15:  # Likely microseconds
                    timestamps = (timestamps * 1000).astype(np.int64)
                else:
                    # Assume already in nanoseconds
                    timestamps = timestamps.astype(np.int64)

        provider_ids = events_df['provider_id'].to_numpy().astype(np.int32)
        bids = events_df['bid'].to_numpy().astype(np.float64)
        asks = events_df['ask'].to_numpy().astype(np.float64)

        # Debug info
        logger.info(f"Timestamp range: {timestamps.min() / 1e9:.2f}s to {timestamps.max() / 1e9:.2f}s")
        logger.info(f"Price range: {bids.min():.4f} to {bids.max():.4f}")

        # Process with enhanced algorithm
        synthetic_prices, has_synthetic, outliers, gaps, synthetic_count = \
            process_events_advanced_numba(
                timestamps,
                provider_ids,
                bids,
                asks,
                self.provider_qualities,
                self.n_providers
            )

        # Fill small gaps to improve continuity
        synthetic_prices = self.fill_small_gaps(synthetic_prices, timestamps, max_gap_seconds=0.5)

        # Update has_synthetic array
        has_synthetic = ~np.isnan(synthetic_prices)
        synthetic_count = np.sum(has_synthetic)

        elapsed = time.time() - start_time

        logger.info(f"Processed in {elapsed:.2f}s ({len(events_df) / elapsed:.0f} events/sec)")
        logger.info(f"Generated {synthetic_count:,} synthetic prices "
                    f"({synthetic_count / len(events_df) * 100:.1f}% fill rate)")
        logger.info(f"Outliers detected: {outliers}, Gaps filled: {gaps}")

        # Create result DataFrame
        result_df = events_df.with_columns([
            pl.Series('synthetic_mid', synthetic_prices),
            pl.Series('has_synthetic', has_synthetic)
        ])

        # Filter to valid synthetic prices
        result_df = result_df.filter(pl.col('has_synthetic'))

        # Replace the current fallback with this improved version
        if len(result_df) == 0:
            logger.warning("No synthetic prices generated - using enhanced fallback")

            # Try different fallback strategies
            mid_prices = (bids + asks) / 2.0

            # Strategy 1: Weighted average by provider quality
            valid_mask = ~np.isnan(mid_prices)
            if np.any(valid_mask):
                weighted_avg = np.average(
                    mid_prices[valid_mask],
                    weights=self.provider_qualities[provider_ids[valid_mask]]
                )
            else:
                weighted_avg = np.nan

            # Strategy 2: Median of recent prices
            recent_mask = timestamps > (timestamps[-1] - 60e9)  # Last 60 seconds
            if np.any(recent_mask):
                median_price = np.median(mid_prices[recent_mask])
            else:
                median_price = np.median(mid_prices) if len(mid_prices) > 0 else 0.0

            # Use the more stable option
            if not np.isnan(weighted_avg):
                fallback_price = weighted_avg
            else:
                fallback_price = median_price

            # Use the middle timestamp
            mid_idx = len(events_df) // 2
            result_df = pl.DataFrame({
                'timestamp': [events_df['timestamp'][mid_idx]],
                'synthetic_mid': [fallback_price],
                'provider_id': [0]
            })

        # Drop helper column
        if 'has_synthetic' in result_df.columns:
            result_df = result_df.drop('has_synthetic')

        return result_df


# ============================================================================
# MAIN PROCESSING FUNCTION
# ============================================================================

def process_tick_data_event_driven(
        provider_files: Dict[str, str],
        provider_scores: Dict[str, float],
        config
) -> Dict:
    """
    Process tick data with enhanced event-driven model
    """
    logger.info("Starting enhanced synthetic price generation")
    start_time = time.time()

    # Load data
    dfs = []
    for i, (provider_name, filepath) in enumerate(provider_files.items()):
        logger.info(f"Loading {provider_name}")

        df = pl.scan_parquet(filepath)

        df = df.select([
            pl.col('timestamp'),
            pl.col('bid'),
            pl.col('ask'),
            pl.lit(i).alias('provider_id'),
            pl.lit(provider_name).alias('provider_name')
        ])

        if not config.full_analysis:
            df = df.tail(config.sample_size // len(provider_files))

        dfs.append(df)

    # Combine and sort
    events_df = pl.concat(dfs, how='vertical_relaxed')
    events_df = events_df.sort('timestamp')
    events_df = events_df.collect()

    logger.info(f"Total events: {len(events_df):,}")

    # Use enhanced model
    model = EnhancedSyntheticModel(n_providers=len(provider_files), config=config)

    # Set provider qualities
    for i, (name, score) in enumerate(provider_scores.items()):
        model.update_provider_quality(i, score)
        logger.info(f"{name} quality: {score:.4f}")

    # Process events
    result_df = model.process_events(events_df)

    elapsed = time.time() - start_time

    # Statistics
    stats = {
        'total_events': len(events_df),
        'synthetic_prices_generated': len(result_df),
        'fill_rate': len(result_df) / len(events_df) if len(events_df) > 0 else 0,
        'processing_time': elapsed,
        'events_per_second': len(events_df) / elapsed if elapsed > 0 else 0,

    }

    logger.info(f"Final: {len(result_df):,} synthetic prices from {len(events_df):,} events")
    logger.info(f"Fill rate: {stats['fill_rate'] * 100:.1f}%")

    return {
        'synthetic_df': result_df,
        'synthetic_history': [],
        'statistics': stats
    }


