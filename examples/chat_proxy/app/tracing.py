"""Separate TracerProvider for Chat Proxy Phoenix project."""

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource

from app.config import settings

# Create isolated tracer for chat proxy project
_resource = Resource.create({
    "service.name": "chat-proxy",
    "openinference.project.name": "chat_proxy",  # Phoenix project name
})

_tracer_provider = TracerProvider(resource=_resource)
_otlp_exporter = OTLPSpanExporter(endpoint=f"{settings.phoenix_host}/v1/traces")
_tracer_provider.add_span_processor(SimpleSpanProcessor(_otlp_exporter))

# Get tracer for this project
tracer = _tracer_provider.get_tracer("chat-proxy")
