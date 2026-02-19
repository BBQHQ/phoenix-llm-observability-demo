"""Chat Proxy - Unified chat proxy for Claude + LM Studio with Phoenix tracing."""

import time
import logging

from fastapi import FastAPI, BackgroundTasks
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.proxy import ChatProxy
from app.evaluator import run_evals_background, get_evaluator

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("chat_proxy")

app = FastAPI(
    title="Chat Proxy",
    description="Unified chat proxy for Claude + LM Studio with Phoenix tracing",
    version="1.0.0",
)

# Singleton proxy instance
_proxy: ChatProxy | None = None


def get_proxy() -> ChatProxy:
    """Get or create proxy instance."""
    global _proxy
    if _proxy is None:
        _proxy = ChatProxy()
        logger.info("Chat proxy initialized")
    return _proxy


# =============================================================================
# OpenAI-Compatible Schemas
# =============================================================================

class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: list[Message]
    temperature: float | None = 0.7
    max_tokens: int | None = 4096
    stream: bool = False


class Choice(BaseModel):
    index: int = 0
    message: Message
    finish_reason: str = "stop"


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Usage


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int = 1739600000
    owned_by: str


class ModelsResponse(BaseModel):
    object: str = "list"
    data: list[ModelInfo]


# =============================================================================
# Endpoints
# =============================================================================

@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy", "service": "chat-proxy"}


@app.get("/v1/models")
async def list_models():
    """List all available models (Claude + LM Studio)."""
    proxy = get_proxy()
    models = await proxy.list_models()
    logger.info(f"Listed {len(models)} models")
    return ModelsResponse(data=[ModelInfo(**m) for m in models])


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest, background_tasks: BackgroundTasks):
    """
    OpenAI-compatible chat completions with unified Phoenix tracing.

    Routes to Anthropic (claude-*) or LM Studio (other models).
    All requests are traced in the 'chat_proxy' Phoenix project.
    """
    proxy = get_proxy()
    messages = [{"role": m.role, "content": m.content} for m in request.messages]

    logger.info(f"Chat request: model={request.model}, messages={len(messages)}, stream={request.stream}")

    # Run evals in background (7s delay for span flush)
    background_tasks.add_task(run_evals_background)

    if request.stream:
        return StreamingResponse(
            proxy.chat_stream(
                model=request.model,
                messages=messages,
                temperature=request.temperature or 0.7,
                max_tokens=request.max_tokens or 4096,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            }
        )

    # Non-streaming
    result = await proxy.chat(
        model=request.model,
        messages=messages,
        temperature=request.temperature or 0.7,
        max_tokens=request.max_tokens or 4096,
    )

    response_id = f"chatcmpl-{int(time.time())}"

    logger.info(f"Chat response: tokens={result.get('input_tokens', 0)}+{result.get('output_tokens', 0)}")

    return ChatResponse(
        id=response_id,
        created=int(time.time()),
        model=request.model,
        choices=[
            Choice(
                message=Message(role="assistant", content=result["content"])
            )
        ],
        usage=Usage(
            prompt_tokens=result.get("input_tokens", 0),
            completion_tokens=result.get("output_tokens", 0),
            total_tokens=result.get("input_tokens", 0) + result.get("output_tokens", 0),
        ),
    )


@app.post("/v1/evals/run")
async def run_evals(minutes_back: int = 60):
    """
    Run evaluations on recent chat spans.

    Evaluates conversation_quality, response_relevance, and engagement.
    Results are logged as annotations in Phoenix.
    """
    logger.info(f"Running evals for past {minutes_back} minutes")
    evaluator = get_evaluator()
    return evaluator.evaluate_all(minutes_back=minutes_back)


@app.on_event("shutdown")
async def shutdown():
    """Clean up resources on shutdown."""
    global _proxy
    if _proxy:
        await _proxy.close()
        logger.info("Chat proxy shutdown")
