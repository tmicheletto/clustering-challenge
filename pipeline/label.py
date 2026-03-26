import json

import openai
from pydantic import BaseModel

LLM_MODEL = "gpt-4o-mini"


class ThemeOutput(BaseModel):
    label: str
    description: str


SYSTEM_PROMPT = """You are an analyst identifying themes in employee survey comments.
You will receive a set of comments that have been grouped by semantic similarity.
Comments may be in various languages. Your job is to:
1. Provide a short theme label in English (3-6 words)
2. Write a one-sentence description of the theme in English

Respond with valid JSON matching this schema:
{
  "label": "string",
  "description": "string"
}"""


def label_cluster(comments: list[dict]) -> ThemeOutput:
    """Use GPT-4o-mini to label a cluster of comments.

    Expects each comment dict to have at least 'response_id' and 'comment' keys.
    """
    client = openai.OpenAI()

    comments_text = "\n".join(
        f"[{c['response_id']}] {c['comment']}" for c in comments
    )

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": comments_text},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )

    raw = json.loads(response.choices[0].message.content)
    return ThemeOutput(**raw)
