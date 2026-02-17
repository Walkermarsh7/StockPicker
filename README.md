**StockPulse: Technical Analysis & ML Price Forecasting**
StockPulse is a full-stack financial analysis tool that leverages the yfinance API to retrieve real-time market data and applies Machine Learning models to predict short-term price movements. The project includes a dedicated research environment (Jupyter Notebook) and a web-based dashboard (Flask) for interactive forecasting.

🚀 Key Features
Real-Time Data Pipeline: Automated retrieval of 2-year daily historical data and live current prices via Yahoo Finance.

Technical Indicator Suite: Calculates essential market signals including:

Moving Averages (MA50, MA200)

Relative Strength Index (RSI)

Average True Range (ATR) for volatility

Volume trends

Hybrid ML Engine: Uses an ensemble of Random Forest, Gradient Boosting, and Ridge Regression models to forecast future stock targets.

Confidence Intervals: Generates lower and upper price bounds based on statistical volatility (ATR).

Interactive Visualization: Dynamic plotting with Matplotlib that highlights the live price against ML targets and technical bands.

🛠️ Tech Stack
Language: Python 3.x

Data Science: Pandas, NumPy, Scikit-learn

Finance API: yfinance

Backend: Flask (Web Framework)

Frontend: HTML/JavaScript (Ajax-driven updates)

Visualization: Matplotlib

📂 Project Structure
app.py: The production Flask server handling API requests, model inference, and dynamic image generation.

Stock.ipynb: A research-focused notebook used for model prototyping, technical indicator testing, and exploratory data analysis (EDA).

templates/: (Ensure you have this directory) Contains the index.html for the dashboard UI.

🚦 Quick Start
1. Prerequisites
2. Run the Dashboard
Open your terminal in the project folder.

Start the Flask server:

Enter any ticker symbol (e.g., AAPL, TSLA, NVDA) to generate a forecast.

📊 How It Works (The ML Logic)
The system treats forecasting as a regression problem. It uses historical price action, RSI (momentum), and Volume (conviction) as input features.

Standardization: Data is scaled using StandardScaler to ensure the ML models handle different stock price magnitudes accurately.

Inference: The models generate a "Target Price" for the next period.

Boundaries: The system calculates a volatility buffer using ATR to show the "Margin of Safety."

📝 Disclaimer
This project is for educational and research purposes only. It is not financial advice. Algorithms can be wrong, especially in volatile markets.
