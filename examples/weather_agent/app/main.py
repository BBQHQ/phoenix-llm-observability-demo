"""FastAPI entry point for Weather Agent."""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.agent import WeatherAgent
from app.evaluator import run_weather_evals_background

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("weather_agent")


class QueryRequest(BaseModel):
    """Request model for weather queries."""
    question: str


class QueryResponse(BaseModel):
    """Response model for weather queries."""
    response: str
    tool_calls: list
    iterations: int
    usage: dict | None = None
    error: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    logger.info("Weather Agent starting up...")
    yield
    logger.info("Weather Agent shutting down...")


app = FastAPI(
    title="Weather Agent",
    description="AI agent that answers weather questions using Anthropic tool calling",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Agent instance
_agent: WeatherAgent | None = None


def get_agent() -> WeatherAgent:
    """Get or create the weather agent."""
    global _agent
    if _agent is None:
        _agent = WeatherAgent()
    return _agent


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "weather-agent"}


@app.post("/query", response_model=QueryResponse)
async def query_weather(request: QueryRequest):
    """
    Ask a weather-related question.

    The agent will use Anthropic tool calling to fetch weather data and provide a response.
    All traces are sent to Phoenix for observability.
    """
    logger.info(f"Weather query: {request.question[:100]}...")

    agent = get_agent()
    result = await agent.run(request.question)

    # Trigger evals in background (non-blocking)
    asyncio.create_task(run_weather_evals_background())

    logger.info(f"Response generated with {len(result.get('tool_calls', []))} tool calls")
    return QueryResponse(**result)


@app.post("/evals/run")
async def run_evals(minutes_back: int = 60):
    """Manually trigger weather agent evaluations."""
    from app.evaluator import get_weather_evaluator

    logger.info(f"Running evals for past {minutes_back} minutes")
    evaluator = get_weather_evaluator()
    loop = asyncio.get_event_loop()
    results = await loop.run_in_executor(
        None,
        lambda: evaluator.evaluate_all(minutes_back=minutes_back)
    )
    return results
