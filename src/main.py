from text_processor import text_loader,text_chunker
from embedding import text_vector,question_vector,top_similar_chunks
from LLM import get_answers

def main(question,file_path):
    text = text_loader(file_path)
    text_chunks = text_chunker(text)
    chunk_vector = text_vector(text_chunks)
    question_vectors = question_vector(question)
    top_chunks = top_similar_chunks(question_vectors,chunk_vector,text_chunks)
    response = get_answers(question,top_chunks)

    return response

if __name__ == "__main__":
    print(main("what should I watch in the suspense thriller genre?",r"D:\EDUCATION\AI\PRACTICE\BY OM (RAG PIPELINE) V1\data\knowledge.txt"))
