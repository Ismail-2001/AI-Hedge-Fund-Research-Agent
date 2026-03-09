import os
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
import datetime
import operator
from typing import TypedDict, List, Optional, Annotated, Any
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, SystemMessage
from langchain.agents import create_openai_tools_agent, AgentExecutor
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from hedge_fund_prompts import (
    ORCHESTRATOR_PROMPT,
    RISK_MANAGER_PROMPT,
    build_agent_prompt,
    build_agent_prompt_with_portfolio,
    HedgeFundState,
    MARKET_SENTIMENT_PROMPT,
    FUNDAMENTAL_ANALYST_PROMPT,
    TECHNICAL_ANALYST_PROMPT,
    ALPHA_GENERATOR_PROMPT,
    REPORT_WRITER_PROMPT
)
from models import (
    SentimentOutput,
    FundamentalOutput,
    TechnicalOutput,
    RiskOutput,
    AlphaOutput,
    ReportOutput
)
from tools.sentiment_tools import get_news_sentiment_tool, get_social_sentiment_tool, get_options_sentiment_tool
from tools.fundamental_tools import get_company_financials_tool, get_valuation_metrics_tool, query_sec_filings_rag_tool
from tools.technical_tools import get_historical_prices_tool, get_key_levels_tool
from tools.report_tools import generate_word_document_tool
import json

# Define node functions
async def sentiment_node(state: dict):
    print(f"--- Running MarketSentimentAgent for {state['ticker']} ---")
    llm = ChatOpenAI(model_name="gpt-4o", temperature=0.1)
    tools = [get_news_sentiment_tool, get_social_sentiment_tool, get_options_sentiment_tool]
    agent = create_openai_tools_agent(llm, tools, build_agent_prompt(MARKET_SENTIMENT_PROMPT))
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
    result = agent_executor.invoke({"input": f"Perform market sentiment analysis for {state['ticker']} based on news, social, and options data. Return ONLY valid JSON matching the SentimentOutput schema."})
    
    try:
        output_dict = json.loads(result['output'])
    except:
        output_dict = {"error": "Failed to parse JSON", "raw_output": result['output']}
    return {"sentiment_analysis": output_dict, "completed_agents": ["market_sentiment"]}

async def fundamental_node(state: dict):
    print(f"--- Running FundamentalAnalyst for {state['ticker']} ---")
    llm = ChatAnthropic(model_name="claude-3-5-sonnet-20240620", temperature=0.1)
    tools = [get_company_financials_tool, get_valuation_metrics_tool, query_sec_filings_rag_tool]
    agent = create_openai_tools_agent(llm, tools, build_agent_prompt(FUNDAMENTAL_ANALYST_PROMPT))
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
    result = agent_executor.invoke({"input": f"Perform fundamental SEC financial analysis for {state['ticker']}. Return ONLY valid JSON matching the FundamentalOutput schema."})
    
    try:
        output_dict = json.loads(result['output'])
    except:
        output_dict = {"error": "Failed to parse JSON", "raw_output": result['output']}
    return {"fundamental_analysis": output_dict, "completed_agents": ["fundamental"]}

async def technical_node(state: dict):
    print(f"--- Running TechnicalAnalyst for {state['ticker']} ---")
    llm = ChatAnthropic(model_name="claude-3-5-sonnet-20240620", temperature=0.1)
    tools = [get_historical_prices_tool, get_key_levels_tool]
    agent = create_openai_tools_agent(llm, tools, build_agent_prompt(TECHNICAL_ANALYST_PROMPT))
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
    result = agent_executor.invoke({"input": f"Perform technical price structure and momentum analysis for {state['ticker']}. Return ONLY valid JSON matching the TechnicalOutput schema."})
    
    try:
        output_dict = json.loads(result['output'])
    except:
        output_dict = {"error": "Failed to parse JSON", "raw_output": result['output']}
    return {"technical_analysis": output_dict, "completed_agents": ["technical"]}

async def risk_manager_node(state: dict):
    print(f"--- Running RiskManagerAgent for {state['ticker']} ---")
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model_name="gpt-4o", temperature=0.1)
    
    pm_prompt = RISK_MANAGER_PROMPT
    if state.get("portfolio_profile"):
        pm_prompt = build_agent_prompt_with_portfolio(RISK_MANAGER_PROMPT, state["portfolio_profile"])
        
    messages = [
        SystemMessage(content=pm_prompt),
        HumanMessage(content=f"Assess risk for {state['ticker']}. Return ONLY valid JSON matching the RiskOutput schema.")
    ]
    response = llm.invoke(messages)
    
    try:
        raw_json = response.content.strip()
        if raw_json.startswith("```json"):
            raw_json = raw_json[7:-3].strip()
        risk_dict = json.loads(raw_json)
    except:
        risk_dict = {"error": "Failed to parse Risk Output"}
        
    return {"risk_analysis": risk_dict, "completed_agents": ["risk_manager"]}

async def alpha_generator_node(state: dict):
    print(f"--- Running AlphaGeneratorAgent for {state['ticker']} ---")
    llm = ChatOpenAI(model_name="gpt-4o", temperature=0.1)
    context = f"Sentiment: {state.get('sentiment_analysis')} | Fundamental: {state.get('fundamental_analysis')} | Technical: {state.get('technical_analysis')} | Risk: {state.get('risk_analysis')}"
    
    messages = [
        SystemMessage(content=build_agent_prompt(ALPHA_GENERATOR_PROMPT)),
        HumanMessage(content=f"Synthesize the following signals for {state['ticker']}: {context}. Return ONLY valid JSON matching the AlphaOutput schema.")
    ]
    response = llm.invoke(messages)
    
    try:
        raw_json = response.content.strip()
        if raw_json.startswith("```json"):
            raw_json = raw_json[7:-3].strip()
        output_dict = json.loads(raw_json)
    except:
        output_dict = {"error": "Failed to parse JSON", "raw_output": response.content}
    return {"alpha_signal": output_dict, "completed_agents": ["alpha_generator"]}

async def report_writer_node(state: dict):
    print(f"--- Running ReportWriterAgent for {state['ticker']} ---")
    llm = ChatOpenAI(model_name="gpt-4o", temperature=0.1)
    tools = [generate_word_document_tool]
    agent = create_openai_tools_agent(llm, tools, build_agent_prompt(REPORT_WRITER_PROMPT))
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
    context = f"Alpha Signal: {state.get('alpha_signal')}. Complete Context: Sentiment: {state.get('sentiment_analysis')} | Fundamental: {state.get('fundamental_analysis')} | Technical: {state.get('technical_analysis')} | Risk: {state.get('risk_analysis')}"
    result = agent_executor.invoke({"input": f"Write an institutional investment memo for {state['ticker']} based on: {context}. Must also generate a Word document. Return ONLY valid JSON matching the ReportOutput schema."})
    
    try:
        output_dict = json.loads(result['output'])
    except:
        output_dict = {"error": "Failed to parse JSON", "raw_output": result['output']}
    
    return {
        "investment_memo": output_dict, 
        "completed_agents": ["report_writer"],
        "timestamp": datetime.datetime.now().isoformat(),
        # For simplicity, extract final signal metrics to top-level state
        "final_conviction": state.get("alpha_signal", {}).get("weighted_conviction", 0),
        "final_signal": state.get("alpha_signal", {}).get("final_signal", "UNKNOWN")
    }

def build_graph():
    from typing import TypedDict
    
    class LocalHedgeFundState(TypedDict):
        messages: Annotated[list, operator.add]
        research_id: str
        ticker: str
        workflow_mode: str
        portfolio_profile: Optional[dict]
        
        sentiment_analysis: Optional[dict]
        fundamental_analysis: Optional[dict]
        technical_analysis: Optional[dict]
        risk_analysis: Optional[dict]
        alpha_signal: Optional[dict]
        investment_memo: Optional[dict]
        
        final_conviction: Optional[float]
        final_signal: Optional[str]
        requires_human_review: bool
        escalation_reason: Optional[str]
        
        errors: Annotated[list, operator.add]
        completed_agents: Annotated[list, operator.add]
        timestamp: str
        
    workflow = StateGraph(LocalHedgeFundState)
    
    workflow.add_node("sentiment", sentiment_node)
    workflow.add_node("fundamental", fundamental_node)
    workflow.add_node("technical", technical_node)
    workflow.add_node("risk", risk_manager_node)
    workflow.add_node("alpha", alpha_generator_node)
    workflow.add_node("report", report_writer_node)
    
    workflow.add_edge("sentiment", "fundamental")
    workflow.add_edge("fundamental", "technical")
    workflow.add_edge("technical", "risk")
    workflow.add_edge("risk", "alpha")
    workflow.add_edge("alpha", "report")
    workflow.add_edge("report", END)
    
    workflow.set_entry_point("sentiment")
    return workflow.compile()

async def run_research_workflow(ticker: str, workflow_mode: str, research_id: str, portfolio_profile: Optional[dict] = None):
    app = build_graph()
    
    initial_state = {
        "messages": [],
        "ticker": ticker,
        "workflow_mode": workflow_mode,
        "research_id": research_id,
        "portfolio_profile": portfolio_profile,
        "errors": [],
        "completed_agents": [],
        "requires_human_review": False
    }
    
    print(f"Starting {workflow_mode} for {ticker}")
    final_state = await app.ainvoke(initial_state)
    return final_state
