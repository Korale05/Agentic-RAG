import os

import numpy as np
from dotenv import load_dotenv

from Code_Snipts.OpenAiEmbedding import get_embedding


load_dotenv()

def cosine_similarity(A,B):
    """
    1 = identical
    0 = unrelated
    -1 = oppisite 
    close to 1 means = similar
    """
    dot_product = np.dot(A,B)
    norm_A = np.linalg.norm(A)
    norm_B = np.linalg.norm(B)

    return dot_product /(norm_A * norm_B)

    

if __name__ == "__main__":
    # Put your test or run code here
    text1 = "Hello Virat Kholi is a Crickter"
    text2 = "Dhoni is also a crickter"
    text3 = "Apples a cake keep Doctors away"

    text1_embedding = get_embedding(text1)[0].embedding
    text2_embedding = get_embedding(text2)[0].embedding
    text3_embedding = get_embedding(text3)[0].embedding

    print(cosine_similarity(text1_embedding,text2_embedding))
    print(cosine_similarity(text1_embedding,text3_embedding))

