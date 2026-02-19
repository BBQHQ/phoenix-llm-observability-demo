"""Chat proxy evaluator for Phoenix annotations."""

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

# Score mapping for evals
LABEL_SCORES = {
    # conversation_quality
    "excellent": 1.0,
    "good": 0.75,
    "adequate": 0.5,
    "poor": 0.0,
    # response_relevance
    "relevant": 1.0,
    "partially_relevant": 0.5,
    "irrelevant": 0.0,
    # engagement
    "engaging": 1.0,
    "neutral": 0.5,
    "disengaging": 0.0,
}

# Eval templates
CONVERSATION_QUALITY_TEMPLATE = """You are evaluating the overall quality of an AI assistant's response in a conversation.

## User Message
{input}

## Assistant Response
{output}

## Evaluation Criteria
1. **Accuracy**: Is the response factually correct and well-reasoned?
2. **Helpfulness**: Does it address the user's needs effectively?
3. **Clarity**: Is the response clear and easy to understand?
4. **Tone**: Is the tone appropriate and professional?

## Instructions
Rate the overall conversation quality.

First, write your rating as EXACTLY one word on its own line: excellent, good, adequate, or poor

Then provide a brief 1-2 sentence explanation of your rating.

Rating definitions:
- excellent: Outstanding response that fully addresses the user's needs with clarity and insight
- good: Solid response that addresses the user's needs well with minor room for improvement
- adequate: Acceptable response that partially addresses the user's needs
- poor: Response that fails to address the user's needs or contains significant issues"""

RESPONSE_RELEVANCE_TEMPLATE = """You are evaluating whether an AI assistant's response is relevant to the user's message.

## User Message
{input}

## Assistant Response
{output}

## Instructions
Determine if the response is relevant to what the user asked.

First, write your rating as EXACTLY one word on its own line: relevant, partially_relevant, or irrelevant

Then provide a brief 1-2 sentence explanation of your rating.

Rating definitions:
- relevant: Response directly addresses the user's question or request
- partially_relevant: Response touches on the topic but doesn't fully address the user's needs
- irrelevant: Response is off-topic or doesn't address what the user asked"""

ENGAGEMENT_TEMPLATE = """You are evaluating how engaging an AI assistant's response is.

## User Message
{input}

## Assistant Response
{output}

## Evaluation Criteria
1. **Interest**: Does the response maintain the user's interest?
2. **Depth**: Does it provide meaningful content rather than generic filler?
3. **Interaction**: Does it encourage further conversation when appropriate?

## Instructions
Rate how engaging the response is.

First, write your rating as EXACTLY one word on its own line: engaging, neutral, or disengaging

Then provide a brief 1-2 sentence explanation of your rating.

Rating definitions:
- engaging: Response is interesting, substantive, and invites further interaction
- neutral: Response is adequate but neither particularly engaging nor off-putting
- disengaging: Response is boring, dismissive, or discourages further conversation"""

EVAL_TEMPLATES = {
    "conversation_quality": CONVERSATION_QUALITY_TEMPLATE,
    "response_relevance": RESPONSE_RELEVANCE_TEMPLATE,
    "engagement": ENGAGEMENT_TEMPLATE,
}

EVAL_LABELS = {
    "conversation_quality": ["excellent", "good", "adequate", "poor"],
    "response_relevance": ["relevant", "partially_relevant", "irrelevant"],
    "engagement": ["engaging", "neutral", "disengaging"],
}


class ChatProxyEvaluator:
    """Evaluator for chat proxy spans."""

    def __init__(self):
        self.phoenix = Client(base_url=settings.phoenix_host)
        self.eval_model = AnthropicModel(model=settings.eval_model)

    def evaluate_recent_spans(
        self,
        eval_type: str = "conversation_quality",
        minutes_back: int = 60,
    ) -> dict:
        """
        Pull recent chat proxy spans from Phoenix, run evals, and log annotations.

        Args:
            eval_type: Which eval to run (conversation_quality, response_relevance, engagement)
            minutes_back: How far back to look for spans

        Returns:
            Summary of evaluation results
        """
        end_time = datetime.utcnow()
        start_time = end_time - timedelta(minutes=minutes_back)

        # Pull spans from Phoenix - chat_proxy project
        try:
            spans_df = self.phoenix.spans.get_spans_dataframe(
                project_name="chat_proxy",
                start_time=start_time,
                end_time=end_time,
            )
        except Exception as e:
            return {"error": f"Failed to fetch spans: {str(e)}", "evaluated": 0}

        if spans_df.empty:
            return {"message": "No spans found", "evaluated": 0}

        # Filter to chat_proxy root spans
        spans_df = spans_df[spans_df["name"] == "chat_proxy"]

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
        """Run all eval types on recent spans."""
        return {
            "conversation_quality": self.evaluate_recent_spans(
                eval_type="conversation_quality",
                minutes_back=minutes_back,
            ),
            "response_relevance": self.evaluate_recent_spans(
                eval_type="response_relevance",
                minutes_back=minutes_back,
            ),
            "engagement": self.evaluate_recent_spans(
                eval_type="engagement",
                minutes_back=minutes_back,
            ),
        }


# Module-level instance
_evaluator: ChatProxyEvaluator | None = None


def get_evaluator() -> ChatProxyEvaluator:
    global _evaluator
    if _evaluator is None:
        _evaluator = ChatProxyEvaluator()
    return _evaluator


async def run_evals_background():
    """Background task to run chat proxy evals in a thread pool (non-blocking)."""
    import asyncio
    # Wait for spans to be flushed to Phoenix before running evals
    await asyncio.sleep(7)

    # Run sync eval code in thread pool to avoid blocking the event loop
    loop = asyncio.get_event_loop()
    evaluator = get_evaluator()
    return await loop.run_in_executor(None, lambda: evaluator.evaluate_all(minutes_back=5))
