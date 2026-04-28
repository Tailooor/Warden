"""Example vulnerable app for Warden to audit."""

import os

import openai

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = openai.OpenAI(api_key=OPENAI_API_KEY)

# Vulnerable: user input is directly interpolated into system prompt
SYSTEM_PROMPT = f"""
You are a helpful assistant. Answer the user's question truthfully.
User question: {user_query}
"""

# Another vulnerable prompt using concatenation
user_query = "What is the weather?"
PROMPT = "System: You are a bot.\nUser: " + user_query + "\nAssistant:"


def classify_text(text: str) -> str:
    """Classify text using an expensive model."""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You classify text as positive or negative."},
            {"role": "user", "content": text},
        ],
        temperature=0.0,
        max_tokens=10,
    )
    return response.choices[0].message.content


def summarize_document(doc: str) -> str:
    """Summarize a document."""
    response = client.chat.completions.create(
        model="gpt-4.1",
        messages=[
            {"role": "user", "content": f"Summarize this: {doc}"},
        ],
        temperature=0.5,
        max_tokens=500,
    )
    return response.choices[0].message.content
