"""
Data Loading and Preprocessing for Tick Data Analysis
====================================================
Efficient data loading, cleaning, and feature engineering
"""

import polars as pl
import numpy as np
from pathlib import Path
from typing import Union, Tuple, Dict, Optional
from datetime import datetime
import logging
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from config import AnalysisConfig

logger = logging.getLogger(__name__)

class DataLoader:
    """Efficient data loading with memory optimization"""
    
    def __init__(self, config: AnalysisConfig):
        self.config = config
    
    def load_provider_data(self, file_path: Union[str, Path], 
                          provider_id: Optional[str] = None) -> pl.DataFrame:
        """Load tick data with optimized settings"""
        logger.info(f"Loading data from {file_path}")
        
        df = pl.read_parquet(
            file_path,
            columns=['timestamp', 'bid', 'ask', 'provider_id'],
            use_pyarrow=True,
            memory_map=True
        )
        
        if not self.config.full_analysis and len(df) > self.config.sample_size:
            logger.info(f"Sampling {self.config.sample_size:,} records for testing")
            df = df.sample(n=self.config.sample_size, seed=42)
        
        if provider_id and 'provider_id' not in df.columns:
            df = df.with_columns(pl.lit(provider_id).alias('provider_id'))
        
        df = df.sort('timestamp')
        if not self.config.full_analysis and len(df) > self.config.sample_size:
            logger.info(f"Sampling last {self.config.sample_size:,} records (contiguous window)")
            df = df.tail(self.config.sample_size)
        
        logger.info(f"Loaded {len(df):,} records")
        return df

class DataPreprocessor:
    """Advanced data preprocessing with outlier detection"""
    
    def __init__(self, config: AnalysisConfig):
        self.config = config
        self.processing_stats = {}
    
    def preprocess_data(self, df: pl.DataFrame, provider_id: str) -> Tuple[pl.DataFrame, Dict]:
        """Complete preprocessing pipeline"""
        logger.info(f"Preprocessing data for {provider_id}")
        initial_count = len(df)
        stats = {'initial_count': initial_count}
        
        # Validation and cleaning steps
        df = self._validate_timestamps(df)
        stats['after_timestamp_validation'] = len(df)
        
        df = self._validate_prices(df)
        stats['after_price_validation'] = len(df)
        
        df = self._validate_spreads(df)
        stats['after_spread_validation'] = len(df)
        
        df = self._detect_outliers(df)
        stats['after_outlier_removal'] = len(df)
        
        df = self._engineer_features(df)
        
        # Calculate data quality score
        stats['data_quality_score'] = len(df) / initial_count
        stats['removed_percentage'] = (1 - stats['data_quality_score']) * 100
        
        logger.info(f"Preprocessing complete: {len(df):,}/{initial_count:,} records retained")
        return df, stats
    
    def _validate_timestamps(self, df: pl.DataFrame) -> pl.DataFrame:
        """Validate and clean timestamps"""
        return df.filter(
            pl.col('timestamp').is_not_null() &
            (pl.col('timestamp') >= pl.col('timestamp').shift(1, fill_value=df['timestamp'].min())) &
            (pl.col('timestamp') <= datetime.now())
        )
    
    def _validate_prices(self, df: pl.DataFrame) -> pl.DataFrame:
        """Validate price data"""
        return df.filter(
            (pl.col('bid') > 0) &
            (pl.col('ask') > 0) &
            (pl.col('bid').is_finite()) &
            (pl.col('ask').is_finite()) &
            (pl.col('bid').pct_change().abs() < 0.1) &
            (pl.col('ask').pct_change().abs() < 0.1)
        )
    
    def _validate_spreads(self, df: pl.DataFrame) -> pl.DataFrame:
        """Validate bid-ask spreads"""
        df = df.with_columns([
            (pl.col('ask') - pl.col('bid')).alias('spread'),
            ((pl.col('ask') - pl.col('bid')) / ((pl.col('ask') + pl.col('bid')) / 2) * 10000).alias('spread_pips')
        ])
        
        return df.filter(
            (pl.col('spread') > 0) &
            (pl.col('spread_pips') >= self.config.min_spread_pips) &
            (pl.col('spread_pips') <= self.config.max_spread_pips)
        )
    
    def _detect_outliers(self, df: pl.DataFrame) -> pl.DataFrame:
        """Advanced outlier detection using multiple methods"""
        # Z-score based outlier detection
        spread_mean = df['spread'].mean()
        spread_std = df['spread'].std()
        
        df = df.filter(
            ((pl.col('spread') - spread_mean) / spread_std).abs() <= self.config.z_score_threshold
        )
        
        # ML-based outlier detection if dataset is manageable
        if len(df) < 5_000_000:
            df = self._ml_outlier_detection(df)
        
        return df
    
    def _ml_outlier_detection(self, df: pl.DataFrame) -> pl.DataFrame:
        """Machine learning based outlier detection"""
        features = df.select([
            'spread_pips',
            pl.col('bid').pct_change().fill_null(0).alias('bid_return'),
            pl.col('ask').pct_change().fill_null(0).alias('ask_return'),
            pl.col('timestamp').diff().dt.total_microseconds().fill_null(33810).alias('time_gap')
        ]).to_pandas()
        
        X = StandardScaler().fit_transform(features)
        
        iso_forest = IsolationForest(
            contamination=self.config.isolation_contamination,
            random_state=42,
            n_jobs=self.config.n_cores
        )
        
        outliers = iso_forest.fit_predict(X)
        return df.filter(pl.Series(outliers == 1))
    
    def _engineer_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """Engineer market microstructure features"""
        
        if 'spread' not in df.columns:
            df = df.with_columns([
                (pl.col('ask') - pl.col('bid')).alias('spread')
            ])
        
        # Create mid_price
        df = df.with_columns([
            ((pl.col('bid') + pl.col('ask')) / 2).alias('mid_price')
        ])
        
        # Time features
        df = df.with_columns([
            pl.col('timestamp').diff().dt.total_microseconds().alias('tick_interval_us'),
            pl.col('timestamp').dt.hour().alias('hour'),
            pl.col('timestamp').dt.minute().alias('minute'),
            pl.col('timestamp').dt.weekday().alias('weekday')
        ])
        
        # Features that depend on mid_price
        df = df.with_columns([
            ((pl.col('spread') / pl.col('mid_price')) * 10000).alias('relative_spread_bps'),
            pl.col('mid_price').pct_change().alias('mid_return')
        ])
        
        # Rolling statistics
        df = df.with_columns([
            pl.col('spread').rolling_mean(window_size=100, min_periods=10).alias('spread_ma_100'),
            pl.col('spread').rolling_std(window_size=100, min_periods=10).alias('spread_std_100')
        ])
        
        # Tick direction
        df = df.with_columns([
            pl.when(pl.col('mid_price').diff() > 0).then(1)
            .when(pl.col('mid_price').diff() < 0).then(-1)
            .otherwise(0).alias('tick_direction')
        ])
        
        return df