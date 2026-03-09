# AlphaOS: AI-Powered Hedge Fund Research Agent

> Industrial-grade AI-driven investment research platform leveraging multi-agent LangGraph orchestration for institutional-quality alpha generation and portfolio intelligence.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)

## 🎯 Overview

**AlphaOS** is an enterprise-grade AI research agent built on LangGraph that synthesizes market sentiment, fundamental analysis, technical indicators, and portfolio risk metrics into nuanced investment signals. The platform delivers institutional-quality investment memos and actionable research with institutional-grade rigor.

This is NOT another sentiment analyzer. This is a **comprehensive investment intelligence system** that combines:
- **NLP-powered market sentiment analysis** (news, social media, options flow)
- **Quantitative fundamental analysis** (SEC filings via RAG, financial metrics)
- **Advanced technical pattern recognition** (price action, momentum, support/resistance)
- **Portfolio-aware risk assessment** (correlation, drawdown, sector concentrations)
- **Conviction-weighted alpha signals** (conviction scoring, investment thesis synthesis)

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      FastAPI Server                          │
│                    (REST API Gateway)                        │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
        ┌──────────────────────────────────┐
        │   LangGraph State Machine        │
        │   (Orchestration Engine)         │
        └──────────────────────────────────┘
         │              │              │
    ┌────▼────┐    ┌────▼────┐    ┌──▼────────┐
    │Sentiment │    │Fundamental│  │ Technical  │
    │Agent     │    │Agent      │  │ Agent      │
    └────┬────┘    └────┬────┘    └──┬────────┘
         │              │              │
         └──────────────┬──────────────┘
                        ▼
              ┌──────────────────────┐
              │  Risk Manager Node   │
              │  (Portfolio Overlay) │
              └──────────┬───────────┘
                         ▼
              ┌──────────────────────┐
              │ Alpha Generator      │
              │ (Signal Synthesis)   │
              └──────────┬───────────┘
                         ▼
              ┌──────────────────────┐
              │ Report Writer        │
              │ (Memo Generation)    │
              └──────────────────────┘
```

### Core Components

| Component | Role | LLM | Data Sources |
|-----------|------|-----|--------------|
| **Sentiment Agent** | Market sentiment analysis | GPT-4o | NewsAPI, Social Media, Options Data |
| **Fundamental Agent** | Financial health & valuation | Claude 3.5 Sonnet | SEC Filings, yFinance, Pinecone RAG |
| **Technical Agent** | Price action & momentum | Claude 3.5 Sonnet | Historical OHLCV, Technical Indicators |
| **Risk Manager** | Portfolio risk overlay | GPT-4o | Position correlations, Greek exposures |
| **Alpha Generator** | Signal synthesis | GPT-4o | All upstream outputs |
| **Report Writer** | Institutional formatting | GPT-4o | Full research context |

## 🚀 Features

- **Multi-Modal Analysis**: Sentiment + Fundamentals + Technicals + Risk in unified framework
- **Portfolio-Aware**: Risk assessment considers existing portfolio correlations and concentrations
- **LangGraph Orchestration**: Async, parallelizable research workflow with state management
- **Institutional Output**: Generates investment memos in Word format with executive summaries
- **SEC Filing Integration**: RAG-powered fundamental analysis grounded in official filings
- **Real-Time Data**: Live market data via yFinance, News via NewsAPI, Options via market data feeds
- **REST API**: Production-ready FastAPI with async support and request validation
- **Extensible Architecture**: Plug-and-play agents, easy to add new data sources or analysis modes

## 📋 Requirements

- Python 3.10+
- API Keys: OpenAI (GPT-4o), Anthropic (Claude 3.5 Sonnet), NewsAPI, SEC API, Pinecone
- ~2GB RAM (more if using full LLM context windows)

## 🔧 Installation

### 1. Clone & Setup

```bash
git clone https://github.com/Ismail-2001/AI-Hedge-Fund-Research-Agent.git
cd AI-Hedge-Fund-Research-Agent
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment

Copy `.env.example` to `.env` and populate API keys:

```bash
cp .env.example .env
```

```env
# LLMs
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=claude-...

# Data Sources
NEWSAPI_KEY=your_newsapi_key
SEC_API_KEY=your_sec_api_key
PINECONE_API_KEY=your_pinecone_key

# Trading (Optional)
ALPACA_API_KEY=your_alpaca_key
ALPACA_SECRET_KEY=your_alpaca_secret
```

### 3. Run the Server

```bash
python main.py
```

Server starts on `http://localhost:8000` with automatic reload enabled.

API docs available at: `http://localhost:8000/docs`

## 📡 API Reference

### POST `/api/v1/research`

Trigger a full institutional research workflow for a given ticker.

**Request:**
```json
{
  "ticker": "AAPL",
  "workflow_mode": "full_research",
  "portfolio_profile": {
    "positions": [{"ticker": "MSFT", "weight": 0.3}, {"ticker": "GOOGL", "weight": 0.2}],
    "benchmark": "SPY",
    "risk_tolerance": "moderate"
  }
}
```

**Query Parameters:**
- `ticker` (required): Stock ticker symbol (e.g., "AAPL")
- `workflow_mode` (optional, default: "full_research"): 
  - `full_research`: Complete sentiment + fundamental + technical + risk + alpha
  - `screening`: Fast sentiment + technical ranking
  - `portfolio_review`: Portfolio-aware risk overlay
  - `macro`: Macro sentiment and sector signals

- `portfolio_profile` (optional): Dict containing existing positions for correlation analysis

**Response:**
```json
{
  "status": "success",
  "data": {
    "research_id": "uuid-here",
    "ticker": "AAPL",
    "sentiment_analysis": {...},
    "fundamental_analysis": {...},
    "technical_analysis": {...},
    "risk_analysis": {...},
    "alpha_signal": {
      "final_signal": "BUY",
      "weighted_conviction": 0.78,
      "thesis": "Strong fundamental beat with technical breakout..."
    },
    "investment_memo": {...},
    "timestamp": "2026-03-09T12:34:56Z"
  }
}
```

### GET `/`

Health check endpoint.

```bash
curl http://localhost:8000/
# {"status": "AlphaOS is operational."}
```

## 💻 Usage Examples

### Python Client

```python
import httpx
import asyncio

async def research_stock():
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "http://localhost:8000/api/v1/research",
            json={
                "ticker": "NVDA",
                "workflow_mode": "full_research",
                "portfolio_profile": {
                    "positions": [{"ticker": "AMD", "weight": 0.15}],
                    "risk_tolerance": "aggressive"
                }
            }
        )
        return response.json()

result = asyncio.run(research_stock())
print(result["data"]["alpha_signal"]["final_signal"])
```

### cURL

```bash
curl -X POST http://localhost:8000/api/v1/research \
  -H "Content-Type: application/json" \
  -d '{
    "ticker": "TSLA",
    "workflow_mode": "full_research"
  }'
```

### JavaScript/Node.js

```javascript
const response = await fetch('http://localhost:8000/api/v1/research', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    ticker: 'GOOG',
    workflow_mode: 'full_research'
  })
});
const result = await response.json();
console.log(result.data.alpha_signal);
```

## 🔄 Workflow Modes

### `full_research` (Default)
Comprehensive institutional analysis:
1. Sentiment (News, Social, Options)
2. Fundamental (Financials, Valuation, Quality)
3. Technical (Price Action, Momentum, Levels)
4. Risk (Portfolio Overlay, Correlation Analysis)
5. Alpha Synthesis (Conviction Scoring)
6. Memo Generation (Institutional Report)

**Latency**: ~30-45 seconds (depending on LLM response times)

### `screening`
Fast ranking for stock screening:
1. Sentiment (Fast news sentiment only)
2. Technical (Price levels and trends)
3. Quick scoring without deep fundamental research

**Latency**: ~10-15 seconds

### `portfolio_review`
Portfolio-aware risk assessment:
1. Risk analysis (correlation to existing positions)
2. Concentration analysis (sector, factor exposure)
3. Single-name vs portfolio contribution to risk

**Latency**: ~15-20 seconds

### `macro`
Macro sentiment and sector rotation:
1. Market sentiment (macro level)
2. Sector correlations
3. Factor exposures

**Latency**: ~20 seconds

## 📊 Output Structure

### Alpha Signal
```json
{
  "final_signal": "BUY|HOLD|SELL",
  "weighted_conviction": 0.0-1.0,
  "sentiment_score": 0.0-1.0,
  "fundamental_score": 0.0-1.0,
  "technical_score": 0.0-1.0,
  "risk_adjusted_return": 0.0-1.0,
  "thesis": "Investment thesis text...",
  "key_catalysts": ["Earnings beat", "New product launch..."],
  "risks": ["Valuation multiple compression", "Regulatory risk..."]
}
```

### Investment Memo
- Executive summary
- Sentiment analysis (quantified)
- Fundamental assessment (multiples, growth, quality)
- Technical setup (price targets, support/resistance)
- Risk factors (market, company-specific, portfolio)
- Investment recommendation with conviction level
- Time horizon and exit criteria
- Generated as .docx file in project directory

## 🧪 Testing

```bash
# Test sentiment analysis
curl -X POST http://localhost:8000/api/v1/research \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AAPL", "workflow_mode": "screening"}'

# Test portfolio analysis
curl -X POST http://localhost:8000/api/v1/research \
  -H "Content-Type: application/json" \
  -d '{
    "ticker": "MSFT",
    "workflow_mode": "portfolio_review",
    "portfolio_profile": {"positions": [{"ticker": "AAPL", "weight": 0.4}]}
  }'
```

## 🏛️ System Design Decisions

### Why LangGraph?
- **State Management**: Explicit state flow prevents hallucinations and enables replay
- **Async Native**: Parallel agent execution (sentiment + fundamental + technical)
- **Debuggability**: Complete execution trace for validation and audit
- **Production Ready**: Used in enterprise LLM applications

### Why LangChain Agents?
- **Tool Integration**: Seamless access to data APIs and calculations
- **Function Calling**: Structured tool use prevents random API calls
- **Memory**: Built-in context management across multi-turn interactions

### Why Claude + GPT-4?
- **Complementary Strengths**: 
  - Claude 3.5 Sonnet: Superior reasoning for fundamental analysis, financial document parsing
  - GPT-4o: Faster, better instruction-following for sentiment and alpha synthesis
- **Cost Optimization**: Different models for different cognitive tasks
- **Redundancy**: Fallback if one service degrades

## 🔐 Security Considerations

- **API Keys**: Never commit `.env` file (included in `.gitignore`)
- **CORS**: Configure appropriate CORS origins in production
- **Rate Limiting**: Implement rate limits on the FastAPI endpoints
- **Input Validation**: Pydantic models validate all request payloads
- **Data Privacy**: Do not log sensitive trading data or portfolio positions

## 🚀 Deployment

### Local Development
```bash
python main.py
```

### Docker (Recommended for Production)
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
docker build -t alphaos .
docker run -p 8000:8000 --env-file .env alphaos
```

### Cloud Deployment
- **AWS**: ECS + ECR + RDS for state persistence
- **GCP**: Cloud Run + Firestore
- **Azure**: Container Instances + Cosmos DB

## 📈 Performance Metrics

| Metric | Target | Current |
|--------|--------|---------|
| End-to-end latency (full_research) | <60s | ~45s |
| Sentiment analysis latency | <15s | ~8s |
| Fundamental analysis latency | <30s | ~25s |
| Availability | >99.9% | ~99% (dev) |
| Concurrent requests | 10+ | 5+ (dev) |

## 🛣️ Roadmap

- [ ] Real-time stream processing for intraday signals
- [ ] Multi-factor alpha models (Fama-French, APT)
- [ ] VectorDB integration for semantic search over earnings transcripts
- [ ] Backtesting framework for signal validation
- [ ] Web UI dashboard for interactive research
- [ ] Webhook alerts for signal changes
- [ ] Institutional custody integration (APIs)

## 📚 Architecture Deep Dive

### State Management
LangGraph maintains a persistent state dictionary:
- **Input**: `ticker`, `workflow_mode`, `portfolio_profile`
- **Intermediate**: Individual agent outputs (sentiment, fundamental, technical, risk)
- **Output**: Final alpha signal and investment memo

State flows through nodes via explicit transitions, ensuring reproducibility.

### Agent Patterns

Each agent follows this pattern:
1. **Tool Access**: retrieve_data() - fetch from APIs
2. **Analysis**: LLM processes data with domain-specific prompt
3. **Output**: Pydantic model validation ensures schema compliance
4. **State Update**: Upsert results to graph state

### Error Handling
- **Graceful Degradation**: Missing data sources don't block workflow
- **Retry Logic**: Exponential backoff on API rate limits
- **Fallbacks**: Default scores if LLM calls fail
- **Logging**: All failures logged for debugging

## 🤝 Contributing

We welcome contributions! Areas for impact:

1. **New Data Sources**
   - Add crypto sentiment analysis
   - Integrate insider trading data
   - Add supply chain risk indicators

2. **New Agents**
   - ESG analysis agent
   - Macro sentiment agent
   - Peer comparison agent

3. **Analysis Improvements**
   - Custom financial metrics
   - Factor model integration
   - Ensemble voting mechanism

### Setup Development Environment
```bash
git clone https://github.com/Ismail-2001/AI-Hedge-Fund-Research-Agent.git
cd AI-Hedge-Fund-Research-Agent
git checkout -b feature/your-feature
python -m venv venv
pip install -r requirements.txt
# Make changes...
git commit -am "Add your feature"
git push origin feature/your-feature
# Open PR
```

## 📄 License

MIT License - see LICENSE file for details

## 📞 Support & Contact

- **Issues**: [GitHub Issues](https://github.com/Ismail-2001/AI-Hedge-Fund-Research-Agent/issues)
- **Discussions**: [GitHub Discussions](https://github.com/Ismail-2001/AI-Hedge-Fund-Research-Agent/discussions)
- **Email**: ismail@example.com

## ⚠️ Disclaimer

This tool is for **research and educational purposes**. It does not constitute investment advice. Always consult with a financial advisor before making investment decisions. Past performance does not guarantee future results. Use at your own risk.

---

**Built with institutional-grade rigor. Shipped with startup speed.**

*Last Updated: March 9, 2026*
