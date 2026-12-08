from OpenAiEmbedding import get_embedding
import chromadb


chroma = chromadb.PersistentClient(path="./chromadbStorage")

company_collection = chroma.get_or_create_collection(
    name="xyz_collection",
    configuration={
        "hnsw":{
            "space" : "cosine"
        }
    }
)

documents=[
        "Leave Policy - Maternity Leave\nMaternity leave is 26 weeks of paid leave for the first two children.",
        "Medical Policy - Maternity Cover\nHospitalization for childbirth is covered up to 75,000 rupees.",
        "Travel Expense - Reimbursement\nSubmit expense claims within 30 days of the trip. Approved claims are reimbursed...",
        "Tech Docs - Deployment Windows\nProduction deployments are allowed on Tuesdays and Thursdays between 11 AM and...",
    ]
embeddings = []
for docs in documents:
    embedding = get_embedding(docs)[0].embedding
    embeddings.append(embedding)

    
company_collection.upsert(
    ids=["c0", "c1", "c2", "c3"],
    documents=documents,
    embeddings=embeddings
)

query = "What is the production deployment"
query_embedding = get_embedding(query)[0].embedding

results = company_collection.query(
    query_embeddings = [query_embedding],
    n_results=1
)
print(results)