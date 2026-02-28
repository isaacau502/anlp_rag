"""LLM generator for RAG pipeline.

Sends a prompt to a local Ollama instance and returns the answer.
"""

import requests

OLLAMA_API_URL = "http://localhost:11434/api/chat"


def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(chunk["text"] for chunk in chunks)
    return (
        "You are a strict data extraction AI. Answer the question using the context provided below.\n"
        "If the context does not contain the answer, use your internal knowledge to provide the most accurate, concise entity or phrase possible.\n"
        "Answer should be concise and in one sentence.\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


class Generator:

    def __init__(self, model_name: str = "mistral",
                 temperature: float = 0.1,
                 max_new_tokens: int = 100,
                 base_url: str = OLLAMA_API_URL):
        self.model_name = model_name
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.base_url = base_url

    def generate(self, prompt: str) -> str:
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "options": {
                "num_predict": self.max_new_tokens,
                "temperature": self.temperature,
            },
            "stream": False,
        }
        response = requests.post(self.base_url, json=payload)
        if response.status_code != 200:
            raise ValueError(f"Failed to generate text: {response.status_code} {response.text}")
        data = response.json()
        if "error" in data:
            raise ValueError(f"Failed to generate text: {data['error']}")
        return data["message"]["content"].strip()
