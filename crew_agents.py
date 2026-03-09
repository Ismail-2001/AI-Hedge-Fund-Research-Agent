import os
os.environ["CREWAI_TELEMETRY"] = "false"
# from crewai import Agent
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from hedge_fund_prompts import (
    MARKET_SENTIMENT_PROMPT,
    FUNDAMENTAL_ANALYST_PROMPT,
    TECHNICAL_ANALYST_PROMPT,
    ALPHA_GENERATOR_PROMPT,
    REPORT_WRITER_PROMPT,
    build_agent_prompt
)

from tools.sentiment_tools import get_news_sentiment_tool, get_social_sentiment_tool, get_options_sentiment_tool
from tools.fundamental_tools import get_company_financials_tool, get_valuation_metrics_tool, query_sec_filings_rag_tool
from tools.technical_tools import get_historical_prices_tool, get_key_levels_tool
from tools.report_tools import generate_word_document_tool

def get_claude_model():
    return ChatAnthropic(model_name="claude-3-5-sonnet-20240620", temperature=0.1)

def get_gpt4o_model():
    return ChatOpenAI(model_name="gpt-4o", temperature=0.1)

def create_market_sentiment_agent():
    return Agent(
        role="MarketSentimentAgent",
        goal="Analyze the emotional temperature of the market",
        backstory=build_agent_prompt(MARKET_SENTIMENT_PROMPT),
        verbose=True,
        allow_delegation=False,
        llm=get_gpt4o_model(),
        tools=[get_news_sentiment_tool, get_social_sentiment_tool, get_options_sentiment_tool]
    )

def create_fundamental_analyst():
    return Agent(
        role="FundamentalAnalyst",
        goal="Dissect company financials and SEC filings to determine intrinsic value",
        backstory=build_agent_prompt(FUNDAMENTAL_ANALYST_PROMPT),
        verbose=True,
        allow_delegation=False,
        llm=get_claude_model(),
        tools=[get_company_financials_tool, get_valuation_metrics_tool, query_sec_filings_rag_tool]
    )

def create_technical_analyst():
    return Agent(
        role="TechnicalAnalyst",
        goal="Analyze price action, volume, and technical indicators",
        backstory=build_agent_prompt(TECHNICAL_ANALYST_PROMPT),
        verbose=True,
        allow_delegation=False,
        llm=get_gpt4o_model(),
        tools=[get_historical_prices_tool, get_key_levels_tool]
    )

def create_alpha_generator():
    return Agent(
        role="AlphaGeneratorAgent",
        goal="Synthesize all signals into a clear, conviction-ranked investment signal",
        backstory=build_agent_prompt(ALPHA_GENERATOR_PROMPT),
        verbose=True,
        allow_delegation=False,
        llm=get_claude_model(),
        tools=[] 
    )

def create_report_writer():
    return Agent(
        role="ReportWriterAgent",
        goal="Synthesize all agent outputs into an institutional investment memo",
        backstory=build_agent_prompt(REPORT_WRITER_PROMPT),
        verbose=True,
        allow_delegation=False,
        llm=get_claude_model(),
        tools=[generate_word_document_tool]
    )
