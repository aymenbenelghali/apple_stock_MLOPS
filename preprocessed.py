import yfinance as yf
from datetime import datetime
import pandas as pd
import os

def download_data(ticker, start_date, end_date, output_path):
    try:
        print(f"Downloading data for {ticker} from {start_date} to {end_date}...")
        data = yf.download(ticker, start=start_date, end=end_date)
        if data.empty:
            raise ValueError("No data downloaded.")
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        data.to_csv(output_path)
        print(f"Data saved to {output_path}")
    except Exception as e:
        print(f"Error: {e}")
def preprocess_data(input_path, output_path):
    try:
        print(f"Preprocessing data from {input_path}...")
        data = pd.read_csv(input_path, index_col=0, parse_dates=True)
        date_range = pd.date_range(start=data.index.min(), end=data.index.max())
        data = data.reindex(date_range).ffill()
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        data.to_csv(output_path)
        print(f"Processed data saved to {output_path}")
    except Exception as e:
        print(f"Error: {e}")
if __name__ == "__main__":
    raw_data_path = os.path.join("data", "raw_data", "aapl_stock_data.csv")
    processed_data_path = os.path.join("data", "processed_data", "aapl_processed_data.csv")
    
    download_data('AAPL', '2022-01-01', datetime.today().strftime('%Y-%m-%d'), raw_data_path)
    preprocess_data(raw_data_path, processed_data_path)