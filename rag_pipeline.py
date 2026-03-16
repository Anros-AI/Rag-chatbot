# 1️⃣ Imports
import whisper
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from openai import OpenAI

client = OpenAI()

# 2️⃣ Load PDF
def load_pdf(path):
    reader = PdfReader(path)
    text = ""

    for page in reader.pages:
        text += page.extract_text()

    return text


# 3️⃣ Transcribe Audio
def transcribe_audio(audio_path):
    model = whisper.load_model("base")
    result = model.transcribe(audio_path)

    return result["text"]


# 4️⃣ Chunk Text
def chunk_text(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_text(text)

    return chunks


# 5️⃣ Store embeddings in ChromaDB
def store_embeddings(chunks):

    embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    client = chromadb.Client()
    collection = client.create_collection("rag_docs")

    for i, chunk in enumerate(chunks):

        embedding = embed_model.encode(chunk).tolist()

        collection.add(
            documents=[chunk],
            embeddings=[embedding],
            ids=[str(i)]
        )

    return collection, embed_model


# 6️⃣ Retrieve relevant chunks
def retrieve(query, collection, embed_model):

    query_embedding = embed_model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    return results["documents"][0]


# 7️⃣ Generate answer
def generate_answer(question, context):

    context_text = "\n".join(context)

    prompt = f"""
Answer the question using the context below.

Context:
{context_text}

Question:
{question}
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content


# 8️⃣ Main pipeline
if __name__ == "__main__":

    pdf_text = load_pdf("data/lecture.pdf")

    audio_text = transcribe_audio("data/lecture_audio.mp3")

    combined_text = pdf_text + audio_text

    chunks = chunk_text(combined_text)

    collection, embed_model = store_embeddings(chunks)

    while True:

        question = input("\nAsk a question: ")

        context = retrieve(question, collection, embed_model)

        answer = generate_answer(question, context)

        print("\nAnswer:", answer)

