from langchain_core.tools import tool
import requests
import os
import yfinance as yf

@tool("get_news_sentiment_tool")
def get_news_sentiment_tool(ticker: str) -> str:
    """
    Fetches recent news articles about the ticker using NewsAPI (if available) 
    or yfinance news fallback, and provides headline context for sentiment analysis.
    """
    news_key = os.getenv("NEWSAPI_KEY")
    if news_key and news_key != "your_newsapi_key_here":
        # Example NewsAPI logic
        url = f"https://newsapi.org/v2/everything?q={ticker}&sortBy=publishedAt&language=en&apiKey={news_key}"
        try:
            res = requests.get(url).json()
            articles = res.get('articles', [])[:10]
            if not articles:
                return f"No recent news found for {ticker} via NewsAPI."
            titles = [f"- {a['title']} ({a.get('source', {}).get('name', 'Unknown')}): {a.get('description', '')}" for a in articles]
            return f"Recent News for {ticker}:\n" + "\n".join(titles)
        except Exception as e:
            return f"Error with NewsAPI: {str(e)}"
    else:
        # Fallback to yfinance news
        try:
            stock = yf.Ticker(ticker)
            news = stock.news
            if not news:
                return f"No recent news found for {ticker} via yfinance."
            titles = [f"- {n.get('title', '')} ({n.get('publisher', '')}): {n.get('relatedTickers', '')}" for n in news[:10]]
            return f"Recent News for {ticker}:\n" + "\n".join(titles)
        except Exception as e:
            return f"Error fetching news: {str(e)}"


@tool("get_social_sentiment_tool")
def get_social_sentiment_tool(ticker: str) -> str:
    """
    Placeholder/Simulation for social media sentiment (Reddit r/wallstreetbets, Twitter).
    In a real environment, this would hit Reddit PRAW API or Twitter API.
    """
    # Simulate data for demonstration purposes
    return f"""
Social Sentiment Summary for {ticker} (Last 48 hours):
- Reddit Mentions: High volume, predominantly bullish.
- Key Narratives: "Earnings beat incoming", "Undervalued compared to peers"
- Twitter Influencers: Mixed, some caution regarding macro environment, but generally holding.
"""

@tool("get_options_sentiment_tool")
def get_options_sentiment_tool(ticker: str) -> str:
    """
    Fetches basic options data (Put/Call ratio proxy) and short interest from yfinance to gauge market sentiment.
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        
        short_pct_float = info.get('shortPercentOfFloat', 'N/A')
        shares_short = info.get('sharesShort', 'N/A')
        implied_shares_outstanding = info.get('impliedSharesOutstanding', 'N/A')
        
        if isinstance(short_pct_float, float):
            short_pct_float = f"{short_pct_float * 100:.2f}%"

        # Try to get basic options data if available
        options_dates = stock.options
        pc_ratio = "N/A"
        if options_dates:
            closest_date = options_dates[0]
            chain = stock.option_chain(closest_date)
            calls_vol = chain.calls['volume'].sum()
            puts_vol = chain.puts['volume'].sum()
            if calls_vol > 0:
                pc_ratio = puts_vol / calls_vol
                pc_ratio = f"{pc_ratio:.2f}"

        return f"""
Options & Short Sentiment for {ticker}:
Short Interest (% of Float): {short_pct_float}
Shares Short: {shares_short}
Put/Call Ratio (current front month proxy): {pc_ratio}
"""
    except Exception as e:
        return f"Error fetching options sentiment data: {str(e)}"
