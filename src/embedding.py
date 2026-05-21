from sentence_transformers import SentenceTransformer
import numpy as np
from text_processor import text_loader,text_chunker
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("all-miniLM-L6-v2")

def text_vector(text_chunks):
    vector = model.encode(text_chunks)
    return vector

def question_vector(question):
    question_vector = model.encode(question)
    return question_vector.reshape(1,-1)

def top_similar_chunks(quesition_vector,chunk_vector,text_chunks):
    similarity = cosine_similarity(quesition_vector,chunk_vector)
    similar_chunks = similarity.flatten()
    similarity_sorted = np.argsort(similar_chunks)
    top_indices = similarity_sorted[-3:]
    top_chunks =[]
    for index in top_indices:
        top_chunks.append(text_chunks[index])
    return top_chunks


if __name__ == "__main__":
    text = text_loader(r"D:\EDUCATION\AI\PRACTICE\BY OM (RAG PIPELINE) V1\data\knowledge.txt")
    text_chunks = text_chunker(text)
    chunk_vector = text_vector(text_chunks)
    question = "Name one romance kdrama I can watch."
    question_vectors = question_vector(question)
    print(top_similar_chunks(question_vectors,chunk_vector,text_chunks))

