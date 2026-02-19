# Chat Proxy

OpenAI-compatible chat proxy that routes between Anthropic Claude and LM Studio (local models), with unified Phoenix tracing.

## What This Demonstrates

- **OpenAI API Compatibility**: Drop-in replacement for OpenAI endpoints
- **Multi-Backend Routing**: Routes to Claude or LM Studio based on model name
- **Streaming Support**: Full SSE streaming with proper tracing
- **Session Tracking**: Automatic session ID generation for conversation grouping
- **LLM Evaluations**: Automated quality scoring via phoenix-evals

## Quick Start

### With Docker (Recommended)

```bash
# From the root phoenix_example directory
docker-compose up phoenix chat-proxy

# Optionally include Open WebUI for a chat interface
docker-compose --profile with-ui up
```

### Standalone

```bash
cd examples/chat_proxy

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your API key

# Run
uvicorn app.main:app --host 0.0.0.0 --port 8180 --reload
```

## Available Models

| Model ID | Backend | Description |
|----------|---------|-------------|
| `claude-sonnet` | Anthropic | Claude Sonnet 4 |
| `claude-haiku` | Anthropic | Claude 3.5 Haiku |
| *(others)* | LM Studio | Any model loaded in LM Studio |

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/v1/models` | GET | List available models |
| `/v1/chat/completions` | POST | OpenAI-compatible chat |
| `/v1/evals/run` | POST | Manually trigger evaluations |

## Example Request

```bash
# Non-streaming
curl -X POST http://localhost:8180/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet",
    "messages": [
      {"role": "user", "content": "Hello, how are you?"}
    ]
  }'

# Streaming
curl -X POST http://localhost:8180/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet",
    "messages": [
      {"role": "user", "content": "Tell me a story"}
    ],
    "stream": true
  }'
```

## Integration with Open WebUI

The proxy is designed to work with Open WebUI. Configure Open WebUI to use:
- **API Base URL**: `http://chat-proxy:8000/v1` (Docker) or `http://localhost:8180/v1`
- **API Key**: `sk-dummy` (any value works)

## Phoenix Traces

View traces at http://localhost:6006 under the `chat_proxy` project:

```
chat_proxy (CHAIN)
├── session.id: "sess_abc123"
├── chat.model: "claude-sonnet"
├── chat.backend: "anthropic"
└── llm_call (LLM)
    ├── llm.model_name: "claude-sonnet-4-20250514"
    └── llm.provider: "anthropic"
```

## Evaluations

Automatic evaluations run after each request:

| Eval | Labels | Purpose |
|------|--------|---------|
| `conversation_quality` | excellent, good, adequate, poor | Overall response quality |
| `response_relevance` | relevant, partially_relevant, irrelevant | Was the response on-topic? |
| `engagement` | engaging, neutral, disengaging | How interesting was it? |

## Files

```
chat_proxy/
├── app/
│   ├── main.py      # FastAPI entry point with OpenAI endpoints
│   ├── config.py    # Settings from environment
│   ├── proxy.py     # ChatProxy with backend routing
│   ├── tracing.py   # Phoenix tracing setup
│   └── evaluator.py # LLM-based evaluation
├── Dockerfile
├── requirements.txt
└── README.md
```
