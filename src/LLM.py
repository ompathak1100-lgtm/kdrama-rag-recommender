from groq import Groq
import dotenv
import os
from text_processor import text_loader,text_chunker
from embedding import text_vector,question_vector,top_similar_chunks

api_key = os.environ.get("GROQ_API_KEY")
llm = Groq(api_key =api_key)

def get_answers(question,top_chunks):
  prompt = f'''you will be provides with the question which is {question} and the context which is {top_chunks}
    you need to answer the question only from the context provided in this prompt don't use external data at all.'''
    
  question_sent = llm.chat.completions.create(model="llama-3.3-70b-versatile",messages=[{"role":"user","content":prompt}])
  response = question_sent.choices[0].message.content

  return response

if __name__ == "__main__":
  text = text_loader(r"D:\EDUCATION\AI\PRACTICE\BY OM (RAG PIPELINE) V1\data\knowledge.txt")
  text_chunks = text_chunker(text)
  chunk_vector = text_vector(text_chunks)
  question = "Name one romance kdrama I can watch."
  question_vectors = question_vector(question)
  top_chunks = top_similar_chunks(question_vectors,chunk_vector,text_chunks)
  print(get_answers(question,top_chunks))
