from langchain_core.tools import tool
import yfinance as yf
import pandas as pd
import pandas_ta as ta
from alpaca_trade_api.rest import REST, TimeFrame
import os

@tool("get_historical_prices_tool")
def get_historical_prices_tool(ticker: str) -> str:
    """
    Fetches strictly formatted OHLCV and Technical Indicators (RSI, MACD, ATR, EMA) 
    prioritizing Alpaca API real-time data if keys are present, else failing over to limits on YFinance.
    Returns the most recent calculated indicators.
    """
    try:
        alpaca_key = os.getenv("ALPACA_API_KEY")
        alpaca_sec = os.getenv("ALPACA_SECRET_KEY")
        
        df = None
        if alpaca_key and alpaca_key != "your_alpaca_api_key_here":
            api = REST(alpaca_key, alpaca_sec, base_url='https://paper-api.alpaca.markets')
            bars = api.get_bars(ticker, TimeFrame.Day, limit=250).df
            if not bars.empty:
                df = bars
                df.rename(columns={'close':'Close', 'high':'High', 'low':'Low', 'open':'Open', 'volume':'Volume'}, inplace=True)
                source = "Alpaca API (Real-Time Paper)"
        
        if df is None or df.empty:
            stock = yf.Ticker(ticker)
            df = stock.history(period="1y", interval="1d")
            source = "Yahoo Finance (EOD)"

        if df.empty:
            return f"No price data found for {ticker}."
            
        # Add basic indicators computationally
        if len(df) > 20: df['EMA_20'] = ta.ema(df['Close'], length=20)
        if len(df) > 50: df['SMA_50'] = ta.sma(df['Close'], length=50)
        if len(df) > 200: df['SMA_200'] = ta.sma(df['Close'], length=200)
            
        if len(df) > 14: df['RSI_14'] = ta.rsi(df['Close'], length=14)
            
        if len(df) > 26:
            macd = ta.macd(df['Close'], fast=12, slow=26, signal=9)
            if macd is not None and not macd.empty:
                df = pd.concat([df, macd], axis=1)
                
        if len(df) > 14: df['ATR_14'] = ta.atr(df['High'], df['Low'], df['Close'], length=14)
            
        recent_data = df.tail(15).to_string() # Last 15 trading days
        return f"Recent 15-day OHLCV + Indicators for {ticker} [Source: {source}]:\n{recent_data}"
    except Exception as e:
        return f"Error fetching price data: {str(e)}"

@tool("get_key_levels_tool")
def get_key_levels_tool(ticker: str) -> str:
    """
    Calculates key psychological and technical levels (52-week High/Low, Pivot Points) for support/resistance.
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        
        fifty_two_week_high = info.get('fiftyTwoWeekHigh', 'N/A')
        fifty_two_week_low = info.get('fiftyTwoWeekLow', 'N/A')
        current_price = info.get('currentPrice', info.get('regularMarketPrice', 'N/A'))
        
        df = stock.history(period="1mo")
        pivots = "Not enough data for pivot points."
        if not df.empty:
            high = df['High'].max()
            low = df['Low'].min()
            close = df['Close'].iloc[-1]
            
            pivot = (high + low + close) / 3
            r1 = (2 * pivot) - low
            s1 = (2 * pivot) - high
            r2 = pivot + (high - low)
            s2 = pivot - (high - low)
            
            pivots = f"""Pivot Points (Monthly):
Pivot: ${pivot:.2f} | R1: ${r1:.2f} | S1: ${s1:.2f} | R2: ${r2:.2f} | S2: ${s2:.2f}"""
            
        return f"Key Levels for {ticker}:\nCurrent Price: ${current_price}\n52-Week High: ${fifty_two_week_high}\n52-Week Low: ${fifty_two_week_low}\n\n{pivots}"
    except Exception as e:
        return f"Error fetching key levels: {str(e)}"
