# 🎨 Color Trend AI Engine

## Overview
The **Color Trend AI Engine** is an end-to-end pipeline designed to identify, analyze, and predict fashion color trends by scraping visual data from Pinterest. It combines high-performance web scraping, advanced color clustering, and Machine Learning to transform raw images into actionable style insights.

---

##  Key Features

- **Automated Scraping**: Uses `Playwright` to extract high-quality images from Pinterest based on specific keywords and categories.
- **Color Engineering**: Extracts dominant colors using `Colorthief` and performs visual clustering using Euclidean distance in the RGB/HSL space.
- **ML-Powered Scoring**: Re-scores identified colors using a trained `RandomForest` or `SVM` model (via `best_trend_model.joblib`) to distinguish between "noise" and "trending" colors.
- **Backtesting & Validation**: Includes a dedicated script (`backtest.py`) to validate model predictions against historical color data.
- **Interactive Dashboard**: A modern web interface (React/Vite) to visualize the color families, trend scores, and historical evolution.

---

##  Project Structure

- `scraper.py`: The entry point for data collection. Scrapes pins and saves metadata + colors into `colors.db`.
- `analyze.py`: The core engine. Performs clustering, HSL conversion, and applies the ML scoring model.
- `backtest.py`: Performance validation script.
- `train_model.py`: Training pipeline for the trend prediction model.
- `archives/`: Folder containing local databases (`colors.db`), historical scripts, and temporary result files (excluded from GitHub).
- `dashboard/`: Frontend visualization source code.
- `colors.db`: SQLite database storing scraped pins and extracted colors.
- `results.json`: Final output of the analysis, consumed by the dashboard.

---

##  Installation & Usage

### 1. Requirements
Ensure you have Python 3.10+ installed. Install dependencies:
```bash
pip install -r requirements.txt
playwright install chromium
```

### 2. Run the Pipeline

**Step 1: Scrape Data**
```bash
python scraper.py --keyword "spring fashion 2024" --limit 50
```

**Step 2: Analyze & Predict**
```bash
python analyze.py --db colors.db --top 15
```

**Step 3: Launch Dashboard**
```bash
cd dashboard
npm install
npm run dev
```

---

##  Methodology

Aligned with the portfolio's philosophy, this project uses:
- **Precision**: Precise RGB-to-HSL transformations and visual clustering to group thousands of raw hex codes into meaningful "Trend Clusters".
- **Vision**: A Machine Learning layer that weights frequency, saturation, and historical performance to provide a "Trend Probability Score".

---

*Developped as part of my personal project for my own evolution in Data Science.*
