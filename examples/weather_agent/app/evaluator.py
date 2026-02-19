"""Weather agent evaluator for Phoenix annotations."""

import os
from datetime import datetime, timedelta

import pandas as pd
from phoenix.evals import llm_classify
from phoenix.evals.models import AnthropicModel
from phoenix.client import Client

from app.config import settings

# Ensure ANTHROPIC_API_KEY is set for phoenix-evals
if settings.anthropic_api_key and not os.environ.get("ANTHROPIC_API_KEY"):
    os.environ["ANTHROPIC_API_KEY"] = settings.anthropic_api_key

# Score mapping for weather evals
LABEL_SCORES = {
    # tool_use_accuracy
    "correct": 1.0,
    "incorrect": 0.0,
    # response_quality
    "excellent": 1.0,
    "good": 0.5,
    "poor": 0.0,
}

# Weather-specific eval templates
TOOL_USE_ACCURACY_TEMPLATE = """You are evaluating whether a weather agent correctly used the weather tool.

## User Question
{input}

## Tool Call Details
{tool_calls}

## Evaluation Criteria
1. **Tool Selection**: Did the agent correctly decide to use (or not use) the weather tool?
2. **Parameter Accuracy**: Were the correct city name and units provided?
3. **Appropriate Usage**: Was the tool used for questions that actually require weather data?

## Instructions
Determine if the tool usage was correct or incorrect.

First, write your rating as EXACTLY one word on its own line: correct or incorrect

Then provide a brief 1-2 sentence explanation of your rating.

Rating definitions:
- correct: Tool was used appropriately with correct parameters for the question
- incorrect: Tool was used incorrectly, with wrong parameters, or shouldn't have been used"""

RESPONSE_QUALITY_TEMPLATE = """You are evaluating the quality of a weather agent's response.

## User Question
{input}

## Agent Response
{output}

## Evaluation Criteria
1. **Accuracy**: Does the response correctly convey the weather data?
2. **Completeness**: Does it address all aspects of the user's question?
3. **Clarity**: Is the information presented in a clear, natural way?
4. **Helpfulness**: Does it provide useful context (e.g., suggesting an umbrella for rain)?

## Instructions
Rate the overall response quality.

First, write your rating as EXACTLY one word on its own line: excellent, good, or poor

Then provide a brief 1-2 sentence explanation of your rating.

Rating definitions:
- excellent: Accurate, complete, well-written response that fully addresses the question
- good: Adequate response with minor issues or room for improvement
- poor: Inaccurate, incomplete, or unhelpful response"""

EVAL_TEMPLATES = {
    "tool_use_accuracy": TOOL_USE_ACCURACY_TEMPLATE,
    "response_quality": RESPONSE_QUALITY_TEMPLATE,
}

EVAL_LABELS = {
    "tool_use_accuracy": ["correct", "incorrect"],
    "response_quality": ["excellent", "good", "poor"],
}


class WeatherEvaluator:
    """Evaluator for weather agent spans."""

    def __init__(self):
        self.phoenix = Client(base_url=settings.phoenix_host)
        self.eval_model = AnthropicModel(model=settings.eval_model)

    def evaluate_recent_spans(
        self,
        eval_type: str = "response_quality",
        minutes_back: int = 60,
    ) -> dict:
        """
        Pull recent weather agent spans from Phoenix, run evals, and log annotations.

        Args:
            eval_type: Which eval to run (tool_use_accuracy or response_quality)
            minutes_back: How far back to look for spans

        Returns:
            Summary of evaluation results
        """
        end_time = datetime.utcnow()
        start_time = end_time - timedelta(minutes=minutes_back)

        # Pull spans from Phoenix - weather_agent project
        try:
            spans_df = self.phoenix.spans.get_spans_dataframe(
                project_name="weather_agent",
                start_time=start_time,
                end_time=end_time,
            )
        except Exception as e:
            return {"error": f"Failed to fetch spans: {str(e)}", "evaluated": 0}

        if spans_df.empty:
            return {"message": "No spans found", "evaluated": 0}

        # Filter based on eval type
        if eval_type == "tool_use_accuracy":
            # Need weather_agent_query spans that have tool calls
            spans_df = spans_df[spans_df["name"] == "weather_agent_query"]
        else:
            # response_quality - evaluate weather_agent_query root spans
            spans_df = spans_df[spans_df["name"] == "weather_agent_query"]

        # Check available columns
        input_col = "attributes.input.value" if "attributes.input.value" in spans_df.columns else None
        output_col = "attributes.output.value" if "attributes.output.value" in spans_df.columns else None

        if not input_col or not output_col:
            return {"message": "Required columns not found", "evaluated": 0}

        # Filter to spans with input/output
        has_input = spans_df[input_col].notna()
        has_output = spans_df[output_col].notna()
        filtered_df = spans_df[has_input & has_output].copy()

        if filtered_df.empty:
            return {"message": "No spans with input/output found", "evaluated": 0}

        # Prepare data for evaluation
        if eval_type == "tool_use_accuracy":
            # For tool accuracy, we need to look at tool_calls attribute
            # This is logged as part of the agent result
            eval_df = pd.DataFrame({
                "span_id": filtered_df["context.span_id"],
                "input": filtered_df[input_col],
                "tool_calls": filtered_df[output_col],  # Output contains tool info
            })
        else:
            eval_df = pd.DataFrame({
                "span_id": filtered_df["context.span_id"],
                "input": filtered_df[input_col],
                "output": filtered_df[output_col],
            })

        # Run llm_classify
        template = EVAL_TEMPLATES[eval_type]
        rails = EVAL_LABELS[eval_type]

        results = llm_classify(
            dataframe=eval_df,
            model=self.eval_model,
            template=template,
            rails=rails,
            provide_explanation=True,
            concurrency=3,
        )

        # Build annotations dataframe
        labels = results["label"].values
        scores = [LABEL_SCORES.get(str(l).lower(), 0.0) for l in labels]

        annotations = pd.DataFrame({
            "span_id": eval_df["span_id"].values,
            "label": labels,
            "score": scores,
            "explanation": results["explanation"].values if "explanation" in results.columns else [""] * len(results),
        })

        # Log annotations back to Phoenix
        try:
            self.phoenix.spans.log_span_annotations_dataframe(
                dataframe=annotations,
                annotation_name=eval_type,
                annotator_kind="LLM",
            )
        except Exception as e:
            return {
                "error": f"Failed to log annotations: {str(e)}",
                "evaluated": len(annotations),
                "results": annotations.to_dict("records"),
            }

        # Summary
        label_counts = annotations["label"].value_counts().to_dict()
        return {
            "evaluated": len(annotations),
            "label_counts": label_counts,
            "time_range": {
                "start": start_time.isoformat(),
                "end": end_time.isoformat(),
            },
            "annotations_logged": True,
        }

    def evaluate_all(self, minutes_back: int = 60) -> dict:
        """Run all weather eval types on recent spans."""
        return {
            "tool_use_accuracy": self.evaluate_recent_spans(
                eval_type="tool_use_accuracy",
                minutes_back=minutes_back,
            ),
            "response_quality": self.evaluate_recent_spans(
                eval_type="response_quality",
                minutes_back=minutes_back,
            ),
        }


# Module-level instance
_evaluator: WeatherEvaluator | None = None


def get_weather_evaluator() -> WeatherEvaluator:
    global _evaluator
    if _evaluator is None:
        _evaluator = WeatherEvaluator()
    return _evaluator


async def run_weather_evals_background():
    """Background task to run weather evals in a thread pool (non-blocking)."""
    import asyncio
    # Wait for spans to be flushed to Phoenix before running evals
    await asyncio.sleep(7)

    # Run sync eval code in thread pool to avoid blocking the event loop
    loop = asyncio.get_event_loop()
    evaluator = get_weather_evaluator()
    return await loop.run_in_executor(None, lambda: evaluator.evaluate_all(minutes_back=5))
