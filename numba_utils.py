"""
Numba-optimized Performance Functions
===================================
High-performance computational functions using Numba JIT compilation
"""

import numpy as np
import numba as nb
from numba import jit, prange

@nb.jit(nopython=True, parallel=True, cache=True)
def calculate_returns_numba(prices: np.ndarray) -> np.ndarray:
    """Ultra-fast return calculation using Numba"""
    n = len(prices)
    returns = np.empty(n - 1, dtype=np.float64)
    for i in prange(n - 1):
        if prices[i] != 0:
            returns[i] = (prices[i + 1] - prices[i]) / prices[i]
        else:
            returns[i] = 0.0
    return returns

@nb.jit(nopython=True, cache=True)
def detect_price_jumps_numba(prices: np.ndarray, threshold: float = 0.05) -> np.ndarray:
    """Detect price jumps exceeding threshold"""
    n = len(prices)
    jumps = np.zeros(n, dtype=np.int32)
    for i in range(1, n):
        if prices[i - 1] != 0:
            pct_change = abs((prices[i] - prices[i - 1]) / prices[i - 1])
            if pct_change > threshold:
                jumps[i] = 1
    return jumps

@nb.jit(nopython=True, parallel=True, cache=True)
def calculate_rolling_volatility_numba(returns: np.ndarray, window: int = 100) -> np.ndarray:
    """Calculate rolling volatility using Numba"""
    n = len(returns)
    volatility = np.full(n, np.nan, dtype=np.float64)
    
    for i in prange(window, n):
        window_data = returns[i - window:i]
        volatility[i] = np.std(window_data)
    
    return volatility

@nb.jit(nopython=True, cache=True)
def calculate_tick_completeness_numba(timestamps_ns: np.ndarray, expected_interval_ns: int) -> float:
    """Calculate tick completeness ratio"""
    if len(timestamps_ns) < 2:
        return 0.0
    
    time_span = timestamps_ns[-1] - timestamps_ns[0]
    expected_ticks = time_span / expected_interval_ns
    actual_ticks = len(timestamps_ns)
    
    return min(actual_ticks / max(expected_ticks, 1.0), 1.0)