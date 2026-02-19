"""Weather Agent with Anthropic tool calling."""

import json
import pandas as pd
from anthropic import AsyncAnthropic
from phoenix.client import Client as PhoenixClient

from app.config import settings
from app.tools import WEATHER_TOOLS, get_current_weather
from app.tracing import weather_tracer as tracer

# Phoenix client for logging annotations
_phoenix_client = None


def get_phoenix_client():
    global _phoenix_client
    if _phoenix_client is None:
        _phoenix_client = PhoenixClient(base_url=settings.phoenix_host)
    return _phoenix_client


def log_tool_annotation(span_id: str, status: str, error_message: str = None):
    """Log a tool_call_status annotation to Phoenix."""
    try:
        client = get_phoenix_client()
        annotations = pd.DataFrame({
            'span_id': [span_id],
            'label': [status],
            'score': [1.0 if status == 'success' else 0.0],
            'explanation': [error_message or f'Tool call {status}'],
        })
        client.spans.log_span_annotations_dataframe(
            dataframe=annotations,
            annotation_name='tool_call_status',
            annotator_kind='CODE',
        )
    except Exception:
        # Don't fail the request if annotation logging fails
        pass


def log_root_tool_status(span_id: str, tool_results: list):
    """Log aggregated tool status to root span for trace-level visibility."""
    try:
        client = get_phoenix_client()

        # Determine overall status
        errors = [r for r in tool_results if r.get('status') == 'error']
        if errors:
            status = 'error'
            score = 0.0
            explanation = f"{len(errors)} of {len(tool_results)} tool calls failed"
        else:
            status = 'success'
            score = 1.0
            explanation = f"All {len(tool_results)} tool calls succeeded"

        annotations = pd.DataFrame({
            'span_id': [span_id],
            'label': [status],
            'score': [score],
            'explanation': [explanation],
        })
        client.spans.log_span_annotations_dataframe(
            dataframe=annotations,
            annotation_name='tool_call_status',
            annotator_kind='CODE',
        )
    except Exception:
        pass


def _serialize_content(content):
    """Serialize message content, handling Anthropic SDK objects."""
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        result = []
        for item in content:
            if hasattr(item, "model_dump"):
                result.append(item.model_dump())
            elif isinstance(item, dict):
                result.append(item)
            else:
                result.append(str(item))
        return result
    if hasattr(content, "model_dump"):
        return content.model_dump()
    return str(content)


def _serialize_messages(messages: list) -> str:
    """Serialize messages for tracing, handling Anthropic SDK objects."""
    serializable = []
    for msg in messages:
        if isinstance(msg, dict):
            serializable.append({
                "role": msg.get("role"),
                "content": _serialize_content(msg.get("content"))
            })
        else:
            serializable.append(str(msg))
    return json.dumps(serializable)


class WeatherAgent:
    """Agent that uses tool calling to answer weather questions."""

    def __init__(self):
        self.client = AsyncAnthropic(api_key=settings.anthropic_api_key)
        self.model = settings.member_model

    async def run(self, question: str) -> dict:
        """
        Process a weather-related question using tool calling.

        Args:
            question: User's question about weather

        Returns:
            dict with response, tool_calls made, and metadata
        """
        with tracer.start_as_current_span("weather_agent_query") as root_span:
            root_span.set_attribute("openinference.span.kind", "AGENT")
            root_span.set_attribute("input.value", question)

            # Get root span ID for annotation
            root_span_context = root_span.get_span_context()
            root_span_id = format(root_span_context.span_id, '016x')

            messages = [{"role": "user", "content": question}]
            tool_calls_made = []
            tool_statuses = []  # Track tool call statuses for root annotation
            iterations = 0
            max_iterations = 5  # Safety limit

            system_prompt = """You are a helpful weather assistant. Use the get_current_weather tool to answer questions about weather conditions in cities.

When a user asks about weather:
1. Identify the city they're asking about
2. Use the get_current_weather tool to fetch current conditions
3. Provide a helpful, natural response based on the data

If the user asks about multiple cities, call the tool for each one.
If you can't determine the city, ask for clarification."""

            while iterations < max_iterations:
                iterations += 1

                # LLM call
                with tracer.start_as_current_span("llm_call") as llm_span:
                    llm_span.set_attribute("openinference.span.kind", "LLM")
                    llm_span.set_attribute("llm.model_name", self.model)
                    llm_span.set_attribute("input.value", _serialize_messages(messages))

                    response = await self.client.messages.create(
                        model=self.model,
                        max_tokens=1024,
                        system=system_prompt,
                        tools=WEATHER_TOOLS,
                        messages=messages,
                    )

                    llm_span.set_attribute("llm.token_count.prompt", response.usage.input_tokens)
                    llm_span.set_attribute("llm.token_count.completion", response.usage.output_tokens)
                    llm_span.set_attribute("llm.token_count.total", response.usage.input_tokens + response.usage.output_tokens)
                    llm_span.set_attribute("output.value", json.dumps([c.model_dump() for c in response.content]))

                # Check for end turn (no more tool calls)
                if response.stop_reason == "end_turn":
                    # Extract final text response
                    final_text = ""
                    for block in response.content:
                        if block.type == "text":
                            final_text += block.text

                    root_span.set_attribute("output.value", final_text)
                    root_span.set_attribute("iterations", iterations)

                    # Log tool status annotation to root span for trace-level visibility
                    if tool_statuses:
                        log_root_tool_status(root_span_id, tool_statuses)

                    return {
                        "response": final_text,
                        "tool_calls": tool_calls_made,
                        "iterations": iterations,
                        "usage": {
                            "input_tokens": response.usage.input_tokens,
                            "output_tokens": response.usage.output_tokens,
                        }
                    }

                # Process tool calls
                if response.stop_reason == "tool_use":
                    # Add assistant's response to messages
                    messages.append({
                        "role": "assistant",
                        "content": response.content,
                    })

                    tool_results = []

                    for block in response.content:
                        if block.type == "tool_use":
                            tool_name = block.name
                            tool_input = block.input
                            tool_use_id = block.id

                            # Execute tool
                            with tracer.start_as_current_span("tool_call") as tool_span:
                                tool_span.set_attribute("openinference.span.kind", "TOOL")
                                tool_span.set_attribute("tool.name", tool_name)
                                tool_span.set_attribute("input.value", json.dumps(tool_input))

                                if tool_name == "get_current_weather":
                                    result = await get_current_weather(
                                        city=tool_input.get("city", ""),
                                        units=tool_input.get("units", "metric"),
                                    )
                                else:
                                    result = {"error": f"Unknown tool: {tool_name}"}

                                tool_span.set_attribute("output.value", json.dumps(result))

                                # Get span ID for annotation
                                span_context = tool_span.get_span_context()
                                span_id = format(span_context.span_id, '016x')

                                # Log annotation to Phoenix and track status
                                if "error" in result:
                                    log_tool_annotation(span_id, "error", result.get("error", ""))
                                    tool_statuses.append({'status': 'error', 'error': result.get("error", "")})
                                else:
                                    log_tool_annotation(span_id, "success")
                                    tool_statuses.append({'status': 'success'})

                            tool_calls_made.append({
                                "tool": tool_name,
                                "input": tool_input,
                                "result": result,
                            })

                            tool_results.append({
                                "type": "tool_result",
                                "tool_use_id": tool_use_id,
                                "content": json.dumps(result),
                            })

                    # Add tool results to messages
                    messages.append({
                        "role": "user",
                        "content": tool_results,
                    })

            # Max iterations reached
            root_span.set_attribute("error", "max_iterations_reached")
            return {
                "response": "I apologize, but I couldn't complete your request after multiple attempts.",
                "tool_calls": tool_calls_made,
                "iterations": iterations,
                "error": "max_iterations_reached",
            }
