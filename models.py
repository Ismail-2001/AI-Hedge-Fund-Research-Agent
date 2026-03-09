from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class SourceBreakdown(BaseModel):
    news: Dict[str, Any]
    social: Dict[str, Any]
    analyst: Dict[str, Any]
    options: Dict[str, Any]
    macro: Dict[str, Any]

class Narrative(BaseModel):
    theme: str
    is_new: bool
    momentum: str

class SentimentOutput(BaseModel):
    sentiment_id: str
    ticker: str
    analysis_timestamp: str
    data_window_hours: int = 72
    composite_sentiment_score: float
    sentiment_label: str
    source_breakdown: SourceBreakdown
    dominant_narratives: List[Narrative]
    insider_activity: List[Any]
    short_interest_pct: float
    sentiment_signal: str
    conviction: int
    key_catalysts_detected: List[str]
    sentiment_risks: List[str]
    disclaimer: str = "Sentiment analysis for research only. Not financial advice."

class FundamentalKeyMetrics(BaseModel):
    revenue_growth_3yr_cagr: str
    gross_margin: str
    ebitda_margin: str
    fcf_yield: str
    net_debt_ebitda: float
    roic: str
    pe_ratio: float
    ev_ebitda: float
    p_fcf: float

class FundamentalOutput(BaseModel):
    analysis_id: str
    ticker: str
    company_name: str
    sector: str
    analysis_date: str
    filings_analyzed: List[str]
    financial_health_score: int
    valuation_score: int
    management_quality_score: int
    moat_score: int
    overall_fundamental_score: int
    key_metrics: FundamentalKeyMetrics
    intrinsic_value_estimate: str
    current_price: str
    margin_of_safety: str
    valuation_status: str
    red_flags: List[str]
    moat_type: str
    moat_durability: int
    bull_case: str
    bear_case: str
    peer_ranking: Dict[str, Any]
    sec_filing_citations: List[str]
    fundamental_signal: str
    conviction: int
    disclaimer: str = "Fundamental analysis for research only. Not financial advice."

class TimeframeAlignment(BaseModel):
    weekly: str
    daily: str
    hourly: str

class KeyLevels(BaseModel):
    major_resistance: List[str]
    major_support: List[str]
    pivot_point: str

class Indicators(BaseModel):
    rsi_14: float
    rsi_signal: str
    macd_signal: str
    ma_alignment: str
    above_200sma: bool
    volume_trend: str
    atr_14: float

class TradeSetup(BaseModel):
    setup_quality: str
    direction: str
    entry_price: str
    stop_loss: str
    target_1: str
    target_2: str
    risk_reward_ratio: str
    max_position_risk: str
    setup_invalidation: str

class TechnicalOutput(BaseModel):
    technical_id: str
    ticker: str
    analysis_date: str
    current_price: str
    market_structure: str
    timeframe_alignment: TimeframeAlignment
    key_levels: KeyLevels
    indicators: Indicators
    patterns_detected: List[str]
    trade_setup: TradeSetup
    technical_signal: str
    conviction: int
    technical_summary: str
    disclaimer: str = "Technical analysis for research only. Not financial advice."

class PositionSizing(BaseModel):
    kelly_fraction: str
    atr_based_size: str
    recommended_size_pct: str
    recommended_size_dollars: str
    dollar_risk_on_trade: str
    risk_pct_of_portfolio: str

class PortfolioRiskMetrics(BaseModel):
    current_drawdown_from_peak: str
    daily_var_95: str
    portfolio_beta: float
    max_sector_concentration: str
    cash_position: str

class LiquidityCheck(BaseModel):
    avg_daily_volume: int
    position_as_pct_of_volume: str
    liquidity_risk: str

class RiskLimitsCheck(BaseModel):
    position_limit_ok: bool
    var_limit_ok: bool
    correlation_limit_ok: bool
    liquidity_limit_ok: bool

class RiskOutput(BaseModel):
    risk_id: str
    ticker: str
    portfolio_value: str
    position_sizing: PositionSizing
    portfolio_risk_metrics: PortfolioRiskMetrics
    correlation_flags: List[str]
    liquidity_check: LiquidityCheck
    stress_test_results: Dict[str, Any]
    risk_limits_check: RiskLimitsCheck
    final_approved_size: str
    stop_loss_level: str
    risk_signal: str
    rejection_reason: Optional[str] = None
    requires_human_approval: bool
    disclaimer: str = "Risk analysis for research only. Not financial advice."

class InputSignals(BaseModel):
    sentiment: Dict[str, Any]
    fundamental: Dict[str, Any]
    technical: Dict[str, Any]
    risk: Dict[str, Any]

class InvestmentThesis(BaseModel):
    opportunity: str
    catalysts: List[str]
    risks: List[str]

class AlphaOutput(BaseModel):
    alpha_id: str
    ticker: str
    company_name: str
    signal_date: str
    input_signals: InputSignals
    weighted_conviction: float
    final_signal: str
    entry_price: str
    entry_range: str
    stop_loss: str
    target_1: str
    target_2: str
    risk_reward_ratio: str
    position_size: str
    time_horizon: str
    investment_thesis: InvestmentThesis
    bull_case_return: str
    bear_case_loss: str
    base_case_return: str
    signal_expiry: str
    signal_invalidation_price: str
    disclaimer: str = "Alpha signal for research only. Not financial advice."

class ReportOutput(BaseModel):
    report_id: str
    ticker: str
    report_date: str
    analyst: str = "AlphaOS Research System"
    full_memo_text: str
    executive_summary: str
    signal: str
    conviction: int
    price_targets: Dict[str, str]
    pdf_file_path: str
    docx_file_path: str
    word_count: int
    data_sources: List[str]
    disclaimer: str = "THIS REPORT IS FOR RESEARCH PURPOSES ONLY AND DOES NOT CONSTITUTE FINANCIAL ADVICE, INVESTMENT ADVICE, OR A RECOMMENDATION TO BUY OR SELL ANY SECURITY. ALL INVESTMENT DECISIONS INVOLVE RISK. PAST PERFORMANCE DOES NOT GUARANTEE FUTURE RESULTS. CONSULT A LICENSED FINANCIAL PROFESSIONAL BEFORE MAKING ANY INVESTMENT DECISION."
