from flask import Flask,request,jsonify,render_template
from LLM import get_answers
from main import main

app = Flask(__name__)

@app.route("/api/query", methods =["POST"])
def question_to_answer():
    file = request.get_json()
    question = file["question"]
    file_path = file["file_path"]
    response = main(question,file_path)

    return jsonify({"response":response})

@app.route("/")
def index():
    return render_template("index.html")

app.run()