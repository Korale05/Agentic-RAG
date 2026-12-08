
from ctypes import resize
from Sementatic_Search import cosine_similarity
from OpenAiEmbedding import get_embedding
from google.genai import documents
from numpy import sort
from pypdf import PdfReader
from openai import OpenAI
from dotenv import load_dotenv
import os
load_dotenv()

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

EMBEDING_MODEL = os.getenv("EMBEDDING_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")

def load_documents(folder = KB_FOLDER):
    documents = []
    for docs in sorted(os.listdir(folder)):
        path = os.path.join(folder,docs)
        doc = PdfReader(path)
        text=[]

        for  page in doc.pages:
            text.append(page.extract_text())
        
        full_text = "\n".join(text)
        documents.append(
            {
                "source" : docs,
                "text" : full_text,
                "embedding" : None
            }
        )
    return documents




""" Add Embedding in the documents"""
def add_embedding(documents):
    for doc in documents:
        embed = get_embedding(doc['text'])[0].embedding
        doc["embedding"] = embed
    return documents



""" Search method to search the top k documents"""

def search(query,documents,top_k=1):
    
    query_embedding = get_embedding(query)[0].embedding

    results = []
    for doc in documents:
        score = cosine_similarity(query_embedding,doc["embedding"])
        results.append(
            {
                "score" : score,
                "file" : doc["source"],
                "size" : len(doc["text"])
            }
        )
    results.sort(key=lambda rec : rec["score"],reverse=True)
    return results[:top_k]

""" Testing Method """
def test(user_query,documents,top_k=2):
    res = search(user_query,documents)
    print(res)


if __name__ == "__main__":
    # Put your test or run code here
    documents = load_documents()
    documents = add_embedding(documents)

    test("what is medical policy",documents)








