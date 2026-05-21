# K-Drama RAG Recommender

A RAG-based K-drama recommendation app built with Python and Flask.
Ask questions and get recommendations powered by an LLM with a 
custom knowledge base.It is a complete beginner's learning project.
Safety and security of the code is not guaranteed in any way.

## How it works
1. User submits a question via the web interface
2. Question is converted to an embedding vector
3. Cosine similarity finds the most relevant chunks from the knowledge base
4. Top chunks + question are sent to Llama 3.3 via Groq API
5. LLM returns a grounded, context-aware recommendation

## Tech Stack
- sentence-transformers
- scikit-learn (cosine similarity)
- Groq API (llama-3.3-70b-versatile)
- Flask
- HTML/JavaScript

## Setup
1. Clone the repo
2. Create a virtual environment and install dependencies:
   pip install -r requirements.txt
3. Create a .env file and add your Groq API key:
   GROQ_API_KEY=your_key_here
4. Run the app:
   python src/app.py
5. Visit http://127.0.0.1:5000

## Project Structure
src/
  text_processor.py
  embedding.py
  LLM.py
  main.py
  app.py
  templates/
    index.html
data/
  knowledge.txt