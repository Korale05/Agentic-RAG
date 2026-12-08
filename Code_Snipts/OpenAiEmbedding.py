"""
        Testing the embedding OpenAi sdk
"""

from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

result = client.embeddings.create(
        model=os.getenv("EMBEDDING_MODEL"),
        input="What is my name Sir",
        dimensions=728
    )


def get_embedding(input):
    result = client.embeddings.create(
        model=os.getenv("EMBEDDING_MODEL"),
        input=input,
        dimensions=728
    )
    return result.data



if __name__ == "__main__":
    print(len(result.data))
    # Put your test or run code here

