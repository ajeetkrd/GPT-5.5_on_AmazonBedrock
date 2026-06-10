"""Invoke OpenAI GPT-5.5 on Amazon Bedrock via the Mantle (Responses API) endpoint.

Reference:
https://aws.amazon.com/blogs/aws/get-started-with-openai-gpt-5-5-gpt-5-4-models-and-codex-on-amazon-bedrock/
"""

from __future__ import annotations

import argparse
import os
import sys

from openai import OpenAI, OpenAIError


# Bedrock Mantle endpoint defaults (us-east-2). Override via environment variables.
DEFAULT_REGION = "us-east-2"
DEFAULT_BASE_URL = f"https://bedrock-mantle.{DEFAULT_REGION}.api.aws/openai/v1"
DEFAULT_MODEL_ID = "openai.gpt-5.5"
DEFAULT_DEVELOPER_PROMPT = (
    "You are a software engineer with excellent AWS cloud knowledge. "
    "Be concise and practical."
)


def build_client() -> OpenAI:
    """Build an OpenAI client pointed at the Bedrock Mantle endpoint in us-east-2."""
    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get(
        "AWS_BEARER_TOKEN_BEDROCK"
    )
    if not api_key:
        raise SystemExit(
            "Missing credentials. Set OPENAI_API_KEY (or AWS_BEARER_TOKEN_BEDROCK) "
            "to a Bedrock API key."
        )

    base_url = os.environ.get("OPENAI_BASE_URL", DEFAULT_BASE_URL)
    return OpenAI(base_url=base_url, api_key=api_key)


def invoke_gpt55(
    user_prompt: str,
    *,
    developer_prompt: str = DEFAULT_DEVELOPER_PROMPT,
    model_id: str | None = None,
    reasoning_effort: str = "medium",
    verbosity: str = "low",
) -> str:
    """Send a single-turn request to GPT-5.5 via the Responses API."""
    client = build_client()
    model = model_id or os.environ.get("BEDROCK_OPENAI_MODEL_ID", DEFAULT_MODEL_ID)

    response = client.responses.create(
        model=model,
        input=[
            {"role": "developer", "content": developer_prompt},
            {"role": "user", "content": user_prompt},
        ],
        reasoning={"effort": reasoning_effort},
        text={"verbosity": verbosity},
    )
    return response.output_text


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Invoke GPT-5.5 on Amazon Bedrock (us-east-2) via the Mantle Responses API."
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="User prompt. If omitted, a sample architecture prompt is used.",
    )
    parser.add_argument(
        "--system",
        dest="developer_prompt",
        default=DEFAULT_DEVELOPER_PROMPT,
        help="Developer (system) prompt.",
    )
    parser.add_argument(
        "--model",
        dest="model_id",
        default=None,
        help="Override the model ID (default: openai.gpt-5.5).",
    )
    parser.add_argument(
        "--effort",
        dest="reasoning_effort",
        choices=["minimal", "low", "medium", "high"],
        default="medium",
        help="Reasoning effort level.",
    )
    parser.add_argument(
        "--verbosity",
        choices=["low", "medium", "high"],
        default="low",
        help="Response verbosity.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])

    prompt = args.prompt or (
        "Design a distributed architecture on AWS in Python that should support "
        "100k requests per second across multiple geographic regions."
    )

    try:
        output = invoke_gpt55(
            prompt,
            developer_prompt=args.developer_prompt,
            model_id=args.model_id,
            reasoning_effort=args.reasoning_effort,
            verbosity=args.verbosity,
        )
    except OpenAIError as exc:
        print(f"Bedrock/OpenAI request failed: {exc}", file=sys.stderr)
        return 1

    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
