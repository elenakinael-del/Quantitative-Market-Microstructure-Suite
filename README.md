# Quantitative Market Microstructure Suite

This repository provides an analytical framework for modeling market microstructure, participant interaction, and regime-based volatility. It uses statistical and physics-inspired modeling to identify patterns in liquidity, order-flow toxicity, and systemic herding behavior in gold futures.

## Analytical Modules

* **Order Flow Toxicity Engine**: Quantifies microstructure toxicity by analyzing directional order-flow imbalance using a threshold-based integration approach.


* **Herding & Regime Synchronization**: Implements coupled oscillator dynamics to measure systemic herding intensity and sentiment convergence.


* **Macro-Integrated Positioning**: A dashboard integrating realized volatility, price-level pressure, and macroeconomic indicators to assess market positioning.



## Requirements

* `numpy`, `pandas`, `matplotlib`, `yfinance`, `scipy`, `requests`
* `ffmpeg` (required for MP4 exports)

## Usage

Run the scripts directly to generate visualizations:

```bash
python action_potential_orderbook.py
python gold_dom_heatmap.py
python kuramoto_herding_cascade.py

```

## Disclaimer

This suite is intended for quantitative research purposes only. Please ensure all API keys (e.g., FRED) are managed via environment variables and not hardcoded.
