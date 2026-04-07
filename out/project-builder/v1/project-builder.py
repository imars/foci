import os
import json
import sqlite3
import redis
import yfinance as yf
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from streamlit.elements import chart
from polygon import RESTClient
from datetime import datetime, timedelta
from sklearn.metrics import mean_squared_error
import numpy as np

# Set up Redis connection
redis_client = redis.Redis(host='localhost', port=6379, db=0)

# Set up Streamlit app
st.title("Real-Time Stock Price Monitoring System")

# Define function to fetch and cache data
def fetch_and_cache_data(ticker, interval):
    try:
        data = yf.download(ticker, period='1d', interval=interval)
        redis_client.set(ticker, json.dumps(data.to_dict()))
        return data
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return None

# Define function to get cached data
def get_cached_data(ticker):
    try:
        data = redis_client.get(ticker)
        return pd.DataFrame(json.loads(data))
    except Exception as e:
        print(f"Error retrieving cached data for {ticker}: {e}")
        return None

# Define function to plot data
def plot_data(data):
    fig, ax = plt.subplots()
    ax.plot(data.index, data['Close'])
    ax.set_title(f"Close Price for {data.name}")
    ax.set_xlabel("Time")
    ax.set_ylabel("Price (USD)")
    st.pyplot(fig)

# Define function to send alert
def send_alert(price_move):
    # Send alert via email or other notification system
    print(f"Price moved by {price_move}%")

# Define main function
def main():
    # Set up API credentials
    api_key = os.environ.get('POLYGON_API_KEY')
    client = RESTClient(api_key)

    # Set up ticker list
    tickers = ["AAPL", "TSLA", "GOOGL"]

    # Set up interval and update frequency
    interval = '1m'
    update_frequency = 5  # seconds

    # Fetch and cache data for each ticker
    for ticker in tickers:
        data = fetch_and_cache_data(ticker, interval)
        if data is not None:
            plot_data(data)

    # Set up WebSocket connection for live updates
    ws = client.realtime_stock_price_streamers(tickers)

    # Set up Streamlit app loop
    while True:
        # Fetch live data
        live_data = {}
        for ticker in tickers:
            try:
                live_data[ticker] = fetch_and_cache_data(ticker, interval)
            except Exception as e:
                print(f"Error fetching live data for {ticker}: {e}")

        # Plot live data
        for ticker, data in live_data.items():
            if data is not None:
                plot_data(data)

        # Check for price movements
        for ticker, data in live_data.items():
            if data is not None:
                current_price = data['Close'][-1]
                previous_price = get_cached_data(ticker)['Close'][-1]
                price_move = ((current_price - previous_price) / previous_price) * 100
                if abs(price_move) > 2:
                    send_alert(price_move)

        # Update cache
        for ticker in tickers:
            data = live_data[ticker]
            if data is not None:
                redis_client.set(ticker, json.dumps(data.to_dict()))

        # Wait for update frequency
        time.sleep(update_frequency)

# Run main function
if __name__ == "__main__":
    main()