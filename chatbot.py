import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# Connect to LM Studio
client = OpenAI(
    base_url="http://localhost:1234/v1",
    api_key="lm-studio"
)

# Connect to persistent ChromaDB
chroma_client = chromadb.PersistentClient(path="./chroma_db")

collection = chroma_client.get_or_create_collection(
    name="lecture_docs"
)

# Load embedding model
embed_model = SentenceTransformer("all-MiniLM-L6-v2")


def retrieve_docs(question):
    query_embedding = embed_model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    return results["documents"][0]


def generate_answer(question, context):

    context_text = "\n".join(context)

    prompt = f"""
Answer the question using ONLY the context below.

Context:
{context_text}

Question:
{question}

Answer:
"""

    response = client.chat.completions.create(
        model="google/gemma-3-4b",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )

    return response.choices[0].message.content


print("\n📚 RAG Chatbot Ready!")
print("Type 'exit' to quit.\n")


while True:

    question = input("Ask a question: ")

    if question.lower() == "exit":
        break

    docs = retrieve_docs(question)

    answer = generate_answer(question, docs)

    print("\nAnswer:", answer)
    print("\n" + "-"*50 + "\n")