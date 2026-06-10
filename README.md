# GPT-5.5 on Amazon Bedrock (Mantle)

Minimal Python app that calls OpenAI GPT-5.5 through Amazon Bedrock's Mantle endpoint
(`bedrock-mantle.us-east-2.api.aws`) using the OpenAI Responses API.

Based on the AWS announcement:
[Get started with OpenAI GPT-5.5, GPT-5.4 models, and Codex on Amazon Bedrock](https://aws.amazon.com/blogs/aws/get-started-with-openai-gpt-5-5-gpt-5-4-models-and-codex-on-amazon-bedrock/).

## Setup

```bash
pip install -r requirements.txt

export OPENAI_BASE_URL="https://bedrock-mantle.us-east-2.api.aws/openai/v1"
export OPENAI_API_KEY="<BEDROCK_API_KEY>"
export BEDROCK_OPENAI_MODEL_ID="openai.gpt-5.5"
```

The API key is your Amazon Bedrock API key. GPT-5.5 is currently available in the
US East (Ohio) `us-east-2` Region.

## Run

```bash
# Use the built-in sample prompt
python main.py

# Or provide your own prompt
python main.py "Explain the AWS Well-Architected Framework in 5 bullets."

# Tweak reasoning effort and verbosity
python main.py "Refactor this code..." --effort high --verbosity medium

# Switch to GPT-5.4
python main.py "Summarize this..." --model openai.gpt-5.4
```
