
from Code_Snipts.OpenAiEmbedding import get_embedding
import chromadb
import os
from pypdf import PdfReader
from dotenv import load_dotenv
import re


load_dotenv()

KB_FOLDER = os.getenv("KB_FOLDER")
CHROMA_PATH = os.getenv("CHROMA_PATH")
COLLECTION_NAME = os.getenv("COLLECTION_NAME")

# Initialize ChromaDB client and collection
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    configuration={"hnsw": {"space": "cosine"}},
)

def clean_text(text):
    text = text.replace("\uf0b7", "- ")          # Replace PDF bullet symbol
    text = re.sub(r"[ \t]+", " ", text)          # Collapse multiple spaces
    text = re.sub(r"\n{3,}", "\n\n", text)       # Normalize excessive newlines
    return text.strip()


def load_pdfs(folder = KB_FOLDER):
    """ IT load the document and converted into this formate
        "source" : "file_name",
        "text" : "text",  
    """
    documents = []
    
    for file_name in sorted(os.listdir(folder)):
        if not file_name.lower().endswith(".pdf"):
            continue
        
        path = os.path.join(folder,file_name)
        reader = PdfReader(path)
        text = []
        for page in reader.pages:
            text.append(page.extract_text())
        full_text = clean_text("\n".join(text))
        documents.append(
            {
                "source" : file_name,
                "text" : full_text
            }
        )
    return documents




def chunk_documents(document,chunk_size=600,over_lap=100):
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

def add_embedding_to_Chunks(chunking):
    for chunk in chunking:
        text = chunk["text"]
        embedding = get_embedding(text)[0].embedding
        chunk["embedding"] = embedding
    return chunking

"""
For chromadb we required 3 seperate list
ids , text , embeddings 
"""

def index_documents(folder = KB_FOLDER):
    """ Load Pdfs , chunks the docuemnts , add embedding to the documets , and upsert into the chrome db"""
    documents = load_pdfs(folder)
    chunks = chunk_documents(documents)
    chunking_with_embedding = add_embedding_to_Chunks(chunks)

    ids = [ str(chunk["chunk_id"]) for chunk in chunking_with_embedding]
    texts = [  chunk["text"] for chunk in chunking_with_embedding]
    embeddings = [ chunk["embedding"] for chunk in chunking_with_embedding]
    metadatas = [ {"source" : chunk["source"] } for chunk in chunking_with_embedding]

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )
    print(f"Indexed {len(chunks)} chunks from {len(documents)} PDF(s).")

def search_knowledge_base_using_vectorDB(query:str,top_k:int =3):
    """Embed a query and return the top_k most similar chunks."""

    query_embedding = get_embedding(query)[0].embedding
    return collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )

if __name__ == "__main__":
    # Run this file directly whenever you want to index/update your PDFs
    index_documents()