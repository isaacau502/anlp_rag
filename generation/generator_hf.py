"""LLM generator for RAG pipeline.

Sends a prompt to the HuggingFace Inference API and returns the answer.
"""

import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()


def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(chunk["text"] for chunk in chunks)
    return (
        """You are a helpful assistant. 
        Answer the question ONLY using the context provided below.
        Do not use any prior knowledge.
        Your answer should be concise and in one sentence.
        If the context does not contain the answer, say 'I don't know'.
        \n\n""" + 
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


class Generator:

    API_URL = "https://router.huggingface.co/v1/chat/completions"

    def __init__(self, model_name: str = "mistralai/Mistral-7B-Instruct-v0.2",
                 temperature: float = 0.1,
                 max_new_tokens: int = 100):
        self.model_name = model_name
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

        self.token = os.environ.get('HF_TOKEN')
        if not self.token:
            raise ValueError("HF_TOKEN environment variable is not set")
        self.headers = {"Authorization": f"Bearer {self.token}"}

    def generate(self, prompt: str) -> str:
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_new_tokens,
            "temperature": self.temperature,
        }
        response = requests.post(self.API_URL, headers=self.headers, json=payload)
        if response.status_code != 200:
            raise ValueError(f"Failed to generate text: {response.status_code} {response.text}")
        data = response.json()
        if "error" in data and "loading" in data["error"]:
            time.sleep(10)
            return self.generate(prompt)
        elif "error" in data:
            raise ValueError(f"Failed to generate text: {data['error']}")
        return data["choices"][0]["message"]["content"].strip()
