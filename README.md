# Phoenix LLM Observability Demo

A complete, portable demo of [Arize Phoenix](https://phoenix.arize.com/) for LLM observability, featuring two working agent examples with tracing, evaluations, and annotations.

## What's Included

| Component | Description |
|-----------|-------------|
| **Phoenix** | LLM observability platform with trace visualization |
| **Weather Agent** | Anthropic tool calling demo with weather lookups |
| **Chat Proxy** | OpenAI-compatible proxy routing to Claude or local models |
| **Open WebUI** | Optional chat interface for the proxy |

## Quick Start

### 1. Clone and Configure

```bash
git clone <this-repo>
cd phoenix_example

# Copy environment template
cp .env.example .env

# Edit .env and add your Anthropic API key
# ANTHROPIC_API_KEY=sk-ant-api03-xxxxx
```

### 2. Start Phoenix + All Examples

```bash
# Start everything (Phoenix + both agents)
docker-compose up -d

# Or start with Open WebUI chat interface
docker-compose --profile with-ui up -d
```

### 3. Access Services

| Service | URL | Description |
|---------|-----|-------------|
| **Phoenix UI** | http://localhost:6006 | Trace visualization |
| **Weather Agent** | http://localhost:8200/docs | Weather API docs |
| **Chat Proxy** | http://localhost:8180/docs | Chat API docs |
| **Open WebUI** | http://localhost:8177 | Chat interface (if enabled) |

## Examples

### Weather Agent - Tool Calling

```bash
curl -X POST http://localhost:8200/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the weather in Tokyo and London?"}'
```

Response:
```json
{
  "response": "Currently in Tokyo, the temperature is 18°C with partly cloudy conditions...",
  "tool_calls": [
    {"tool": "get_current_weather", "input": {"city": "Tokyo"}, "result": {...}},
    {"tool": "get_current_weather", "input": {"city": "London"}, "result": {...}}
  ],
  "iterations": 2
}
```

### Chat Proxy - OpenAI Compatible

```bash
curl -X POST http://localhost:8180/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

## Phoenix Features Demonstrated

### 1. Project Isolation
Each agent sends traces to its own Phoenix project:
- `weather_agent` - Weather tool calling traces
- `chat_proxy` - Chat proxy traces

### 2. Span Hierarchy
```
weather_agent_query (AGENT)
├── llm_call (LLM) - Initial request
├── tool_call (TOOL) - get_current_weather
└── llm_call (LLM) - Final response
```

### 3. Semantic Attributes
OpenInference-compatible attributes for LLM tracing:
- `openinference.span.kind`: AGENT, LLM, TOOL, CHAIN
- `input.value` / `output.value`: Request/response content
- `llm.model_name`: Model identifier
- `llm.token_count.*`: Token usage

### 4. LLM Evaluations
Automated evals run after each request:
- **tool_use_accuracy**: Was the tool used correctly?
- **response_quality**: How good was the response?
- **conversation_quality**: Overall conversation rating

### 5. Annotations
Results logged back to Phoenix as trace annotations for filtering and analysis.

## Architecture

```
┌─────────────────┐     ┌─────────────────┐
│  Weather Agent  │     │   Chat Proxy    │
│   (Port 8200)   │     │   (Port 8180)   │
└────────┬────────┘     └────────┬────────┘
         │                       │
         │    OTLP Traces        │
         └───────────┬───────────┘
                     ▼
         ┌─────────────────────┐
         │       Phoenix       │
         │    (Port 6006)      │
         │                     │
         │  - Trace Storage    │
         │  - Visualization    │
         │  - Annotations      │
         └─────────────────────┘
```

## Configuration

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `ANTHROPIC_API_KEY` | Yes | Your Anthropic API key |
| `OPENWEATHERMAP_API_KEY` | No | For real weather data (uses mock if not set) |
| `LMSTUDIO_BASE_URL` | No | LM Studio URL for local models |
| `MEMBER_MODEL` | No | Model for agent queries (default: claude-sonnet-4) |
| `EVAL_MODEL` | No | Model for evaluations (default: claude-sonnet-4) |

### Running Individual Services

```bash
# Just Phoenix
docker-compose up phoenix

# Phoenix + Weather Agent only
docker-compose up phoenix weather-agent

# Phoenix + Chat Proxy only
docker-compose up phoenix chat-proxy
```

## Project Structure

```
phoenix_example/
├── docker-compose.yml      # Main compose file
├── .env.example            # Environment template
├── .gitignore
├── README.md
└── examples/
    ├── weather_agent/      # Tool calling demo
    │   ├── app/
    │   │   ├── main.py     # FastAPI entry
    │   │   ├── agent.py    # WeatherAgent
    │   │   ├── tools.py    # Weather tool
    │   │   ├── tracing.py  # Phoenix setup
    │   │   └── evaluator.py
    │   ├── Dockerfile
    │   └── requirements.txt
    └── chat_proxy/         # OpenAI-compatible proxy
        ├── app/
        │   ├── main.py     # FastAPI entry
        │   ├── proxy.py    # ChatProxy
        │   ├── tracing.py  # Phoenix setup
        │   └── evaluator.py
        ├── Dockerfile
        └── requirements.txt
```

## Key Concepts

### Tracing Setup

Each agent creates its own TracerProvider with a project name:

```python
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.resources import Resource

resource = Resource.create({
    "service.name": "my-agent",
    "openinference.project.name": "my_project",  # Phoenix project
})

tracer_provider = TracerProvider(resource=resource)
tracer = tracer_provider.get_tracer("my-agent")
```

### Creating Spans

```python
with tracer.start_as_current_span("my_operation") as span:
    span.set_attribute("openinference.span.kind", "LLM")
    span.set_attribute("input.value", user_input)

    result = await call_llm(user_input)

    span.set_attribute("output.value", result)
```

### Running Evaluations

```python
from phoenix.evals import llm_classify
from phoenix.client import Client

phoenix = Client(base_url="http://localhost:6006")
spans_df = phoenix.spans.get_spans_dataframe(project_name="my_project")

results = llm_classify(
    dataframe=spans_df,
    template=EVAL_TEMPLATE,
    rails=["good", "bad"],
)

phoenix.spans.log_span_annotations_dataframe(
    dataframe=results,
    annotation_name="quality",
)
```

## Troubleshooting

### Traces not appearing in Phoenix?

1. Check Phoenix is running: `docker-compose logs phoenix`
2. Verify OTLP endpoint is reachable from containers
3. Check agent logs for tracing errors

### Evaluations failing?

1. Ensure `ANTHROPIC_API_KEY` is set
2. Check that spans exist in Phoenix first
3. Try running evals manually: `POST /evals/run`

### Weather agent returning mock data?

Set `OPENWEATHERMAP_API_KEY` for real weather data. The agent works without it but returns mock responses.

## License

MIT
