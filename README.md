#  Tick Data Provider Analysis and Synthetic Price Generation



##  Overview
This repository contains the complete implementation for the Exness Quantitative Researcher assessment, featuring:
- **Part A**: Comprehensive tick data provider analysis using 6-dimension scoring framework
- **Part B**: Event-driven synthetic mid-price generation 

## 📁 Project Structure
```
exness_assessment/
├── README.md                   # This file
├── config.py                   # Configuration settings
├── data_processing.py          # Data loading and preprocessing
├── main_analyzer.py           # Part A analysis orchestrator
├── metrics_calculator.py      # 6-dimension metrics calculation
├── numba_utils.py             # High-performance Numba functions
├── scoring_system.py          # Dynamic scoring and ranking
├── visualization.py           # Visualization engine
├── synthetic_model.py         # Part B synthetic price model
├── run_synthetic.py           # Part B runner script
├── 0.parquet                  # Provider A data file (required)
├── 1.parquet                  # Provider B data file (required)
├── 2.parquet                  # Provider C data file (required)
└── tick_analysis_results/     # Output directory (auto-created)
    ├── provider_ranking.csv
    ├── summary_report.txt
    ├── synthetic_comprehensive_results.json
    └── *.png, *.html (visualizations)
```

## 🛠️ Installation & Setup

### 1. Install Dependencies
```bash
pip install polars numpy pandas numba matplotlib seaborn plotly scikit-learn scipy pathlib polars 
```

### 2. Data Files
Place your tick data files in the project root:
- `0.parquet` (Provider A data)
- `1.parquet` (Provider B data) 
- `2.parquet` (Provider C data)



## Execution Instructions

### Quick Start - Complete Assessment
```bash
# Run Part A (Provider Analysis)
python main_analyzer.py

# Run Part B (Synthetic Price Generation)
python run_synthetic.py
```

### Configuration Options
Edit `config.py` for different analysis modes:

```python
# For full analysis 
full_analysis = True
sample_size = 1_000_000

# For quick testing
full_analysis = False
sample_size = 100_000
```


## 🔬 Methodology

### Part A: 6-Dimension Evaluation Framework
1. **Data Quality (30%)**: Tick completeness, price continuity, spread consistency
2. **Latency Performance (25%)**: Response times, stability, peak hour performance  
3. **Market Microstructure (20%)**: Spread efficiency, price impact, volatility patterns
4. **Reliability (15%)**: Data gaps, consistency, error rates
5. **Coverage (7%)**: Trading hours, extended hours, data density
6. **Cost-Benefit (3%)**: Processing efficiency, quality-adjusted value

### Part B: Event-Driven Synthetic Price Generation
- **Adaptive Kalman Filtering**: Noise reduction and price smoothing
- **Quality-Weighted Averaging**: Uses Part A scores for provider weighting
- **Outlier Detection**: Real-time identification and handling of price anomalies
- **Staleness Penalties**: Time-based decay for stale price data
- **No Forward-Looking Bias**: Only uses data available at each point in time

## 📈 Key Features

### Advanced Analytics
- **25+ Metrics**: Comprehensive evaluation across all dimensions
- **Numba Optimization**: High-performance computing for large datasets
- **Machine Learning**: Isolation Forest for outlier detection
- **Dynamic Scoring**: Adaptive weights based on market conditions

### Event-Driven Architecture
- **Real-Time Processing**: Chronological tick processing
- **Kalman Filtering**: Advanced state estimation for noise reduction
- **Multi-Provider Fusion**: Intelligent aggregation of price feeds
- **Gap Filling**: Smart interpolation for data continuity

### Visualization Suite
- **Interactive Dashboards**: Plotly-based dynamic charts
- **Statistical Reports**: Comprehensive analysis summaries
- **Performance Metrics**: Processing speed and accuracy indicators
- **Comparison Charts**: Before/after improvement visualization

## 📋 Output Files

### Part A Outputs
- `provider_ranking.csv` - Final provider rankings
- `summary_report.txt` - Human-readable analysis report
- `part_a_detailed_metrics.json` - Complete metrics breakdown
- `dashboard.html` - Interactive performance dashboard
- `dimension_analysis.png` - Dimension score comparisons
- `time_series_analysis.png` - Temporal performance metrics
- `microstructure_comparison.html` - Market structure analysis

### Part B Outputs
- `synthetic_comprehensive_results.json` - Complete synthetic model results
- `main_categories_comparison.png` - Synthetic vs provider performance
- `synthetic_comparison.png` - Improvement visualizations


### Performance Optimization

**For Large Datasets (>10M records):**
```python
config = AnalysisConfig(
    full_analysis=True,
    sample_size=2_000_000,
    n_cores=cpu_count()-2
)
```

**For Quick Testing:**
```python
config = AnalysisConfig(
    full_analysis=False,
    sample_size=100_000
)
```




