"""
Configuration and Constants for Tick Data Analysis System
========================================================
Author: Senior Quantitative Research Team
Purpose: Centralized configuration management
"""

from dataclasses import dataclass
from pathlib import Path
import multiprocessing as mp

@dataclass
class AnalysisConfig:
    """Configuration for analysis parameters"""
    sample_size: int = 1_000_000
    full_analysis: bool = False
    n_cores: int = mp.cpu_count() - 1
    chunk_size: int = 500_000
    
    # Time constants
    expected_tick_frequency_ms: float = 33.81
    ticks_per_second: float = 29.6
    
    # Outlier detection parameters
    z_score_threshold: float = 4.0
    isolation_contamination: float = 0.01
    
    # Market hours
    market_open: int = 10 * 60 + 30
    market_close: int = 17 * 60
    
    # Microstructure parameters
    min_spread_pips: float = 0.1
    max_spread_pips: float = 50.0
    
    # Output paths
    output_dir: Path = Path("tick_analysis_results")
    
    def __post_init__(self):
        self.output_dir.mkdir(exist_ok=True)