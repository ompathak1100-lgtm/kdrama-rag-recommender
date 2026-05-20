def text_loader(file):
    with open(file) as f:
        text = f.read()
    return text

def text_chunker(text):
    return text.split("\n")

if __name__ == "__main__":
    text = text_loader(r"D:\EDUCATION\AI\PRACTICE\BY OM (RAG PIPELINE) V1\data\knowledge.txt")
    print(text_chunker(text))
