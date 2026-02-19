"""Weather agent tracing configuration.

Creates a separate TracerProvider for the weather agent to route spans
to the 'weather_agent' project in Phoenix.
"""

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource

from app.config import settings

# Create resource with weather_agent project name
_resource = Resource.create({
    "service.name": "weather-agent",
    "openinference.project.name": "weather_agent",
})

# Create dedicated tracer provider for weather agent
_tracer_provider = TracerProvider(resource=_resource)

# Configure OTLP exporter to send to Phoenix
_otlp_exporter = OTLPSpanExporter(
    endpoint=f"{settings.phoenix_host}/v1/traces",
)
_tracer_provider.add_span_processor(SimpleSpanProcessor(_otlp_exporter))

# Export the tracer for the weather agent to use
weather_tracer = _tracer_provider.get_tracer("weather-agent")
