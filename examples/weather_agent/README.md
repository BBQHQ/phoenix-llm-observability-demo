# Weather Agent

AI-powered weather agent using Anthropic Claude's tool calling to fetch and describe weather conditions.

## What This Demonstrates

- **Anthropic Tool Calling**: Native Claude tool use (not LangChain)
- **Phoenix Tracing**: Full observability with span hierarchy
- **LLM Evaluations**: Automated quality scoring via phoenix-evals
- **Annotations**: Tool call status logged to traces

## Quick Start

### With Docker (Recommended)

```bash
# From the root phoenix_example directory
docker-compose up phoenix weather-agent
```

### Standalone

```bash
cd examples/weather_agent

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your API keys

# Run
uvicorn app.main:app --host 0.0.0.0 --port 8200 --reload
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/query` | POST | Ask a weather question |
| `/evals/run` | POST | Manually trigger evaluations |

## Example Request

```bash
curl -X POST http://localhost:8200/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the weather like in Tokyo?"}'
```

## Response

```json
{
  "response": "Currently in Tokyo, the weather is partly cloudy with a temperature of 18C...",
  "tool_calls": [
    {
      "tool": "get_current_weather",
      "input": {"city": "Tokyo", "units": "metric"},
      "result": {
        "city": "Tokyo",
        "temperature": 18.5,
        "conditions": "partly cloudy"
      }
    }
  ],
  "iterations": 2,
  "usage": {"input_tokens": 250, "output_tokens": 150}
}
```

## Phoenix Traces

View traces at http://localhost:6006 under the `weather_agent` project:

```
weather_agent_query (AGENT)
├── llm_call (LLM) - initial query
├── tool_call (TOOL) - get_current_weather
└── llm_call (LLM) - final response
```

## Evaluations

Automatic evaluations run after each query:

| Eval | Labels | Purpose |
|------|--------|---------|
| `tool_use_accuracy` | correct, incorrect | Did the agent use the tool correctly? |
| `response_quality` | excellent, good, poor | How good is the final response? |

## Files

```
weather_agent/
├── app/
│   ├── main.py      # FastAPI entry point
│   ├── config.py    # Settings from environment
│   ├── agent.py     # WeatherAgent with tool calling
│   ├── tools.py     # OpenWeatherMap tool definition
│   ├── tracing.py   # Phoenix tracing setup
│   └── evaluator.py # LLM-based evaluation
├── Dockerfile
├── requirements.txt
└── README.md
```
