from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from agent_graph import run_research_workflow
import uvicorn
import os
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="AlphaOS - AI Hedge Fund Research Agent",
    description="API for institutional-grade investment research and signal generation.",
    version="1.0.0"
)

class ResearchRequest(BaseModel):
    ticker: str
    workflow_mode: str = "full_research" # full_research, screening, portfolio_review, macro
    portfolio_profile: Optional[Dict[str, Any]] = None

@app.get("/")
def read_root():
    return {"status": "AlphaOS is operational."}

@app.post("/api/v1/research")
async def start_research(request: ResearchRequest):
    try:
        import uuid
        research_id = str(uuid.uuid4())
        
        # Run the LangGraph workflow
        result = await run_research_workflow(
            ticker=request.ticker,
            workflow_mode=request.workflow_mode,
            research_id=research_id,
            portfolio_profile=request.portfolio_profile
        )
        return {"status": "success", "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
