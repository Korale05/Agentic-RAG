
from Utilities.utilities import log
from Code_Snipts.Sementatic_Search import cosine_similarity
from Code_Snipts.OpenAiEmbedding import get_embedding
import json

import os
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader
import re


load_dotenv()


EMBEDING_MODEL = os.getenv("EMBEDDING_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")

def load_documents(folder = KB_FOLDER):
    """ IT load the document and converted into this formate
        "source" : "file_name",
        "text" : "text",
        "embedding" : None   
    """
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


def clean_text(text):
    text = text.replace("\uf0b7", "- ")          # Replace PDF bullet symbol
    text = re.sub(r"[ \t]+", " ", text)          # Collapse multiple spaces
    text = re.sub(r"\n{3,}", "\n\n", text)       # Normalize excessive newlines
    return text.strip()

def load_chunking(document,chunk_size=600,over_lap=100):
    """
        "source" : "file_name",
        "chunk_id" : int,
        "text" : "text of that chunk",
        "embedding" : None"
    """
    chunk_id=0
    chunks = []
    for doc in document:
        text = doc["text"]
        text = clean_text(text)
        start=0
        while start < len(text):
            end = start+chunk_size
            chunks.append(
                {
                    "source" : doc["source"],
                    "chunk_id" : chunk_id,
                    "text" : text[start:end],
                    "embedding" : None
                }
            )
            chunk_id+=1
            start += chunk_size - over_lap
    return chunks



def add_embedding_to_Chunking(chunking):

    for chunk in chunking:
        text = chunk["text"]
        embedding = get_embedding(text)[0].embedding
        chunk["embedding"] = embedding
    return chunking

VECTOR_STORE_FILE = os.getenv("VECTOR_STORE_FILE")

def save_vector_chunk(chunk):
    with open(VECTOR_STORE_FILE,"w",encoding="utf-8") as f:
        json.dump(chunk,f,indent=4)
    log(f"chunk is saved in {VECTOR_STORE_FILE} file")

def load_vector_chunk():
    with open(VECTOR_STORE_FILE,"r",encoding="utf-8") as f:
        log(f"Loaded the chunk from {VECTOR_STORE_FILE} file")
        return json.load(f)


    

def do_embedding():
    print("Chunking is on Progress ....")
    document = load_documents(KB_FOLDER)
    chunking = load_chunking(document)
    chunking_with_embedding = add_embedding_to_Chunking(chunking)
    save_vector_chunk(chunking_with_embedding)
    return chunking_with_embedding
    

def load_chunk():
    if os.path.exists(VECTOR_STORE_FILE):
        chunking = load_vector_chunk()
    else :
        chunking = do_embedding()
        print(f"Created the chunking embedding and stored in {VECTOR_STORE_FILE} file")
    return chunking    


def search(query,top_k=4):
    query_vector = get_embedding(query)[0].embedding
    chunks = load_chunk()
    results =[]
    for chunk in chunks:
        score = cosine_similarity(query_vector,chunk["embedding"])
        results.append(
            {
                "score" : score,
                "source" : chunk["source"],
                "chunk_id" : chunk["chunk_id"],
                "text" : chunk["text"],
            }
        )
    results.sort(key=lambda res : res["score"],reverse=True)

    return results[:top_k]



if __name__ == "__main__":
    # Put your test or run code here
    print(search("what is the leave policy!"))