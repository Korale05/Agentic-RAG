"""
    Tested embedding using google sdk
"""

import os
from google import genai 
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

result = client.models.embed_content(
    model="gemini-embedding-2",
    contents="Hello world"
)

if __name__ == "__main__":
    # Put your test or run code here
    print(result.embeddings[0].values[:5])