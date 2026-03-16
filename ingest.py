import whisper
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

# Persistent Chroma client
chroma_client = chromadb.PersistentClient(path="./chroma_db")


def load_pdf(path):
    reader = PdfReader(path)
    text = ""

    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted

    return text


def transcribe_audio(path):
    model = whisper.load_model("base")
    result = model.transcribe(path)
    return result["text"]


def chunk_text(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    return splitter.split_text(text)


def create_vector_db(chunks):

    model = SentenceTransformer("all-MiniLM-L6-v2")

    collection = chroma_client.get_or_create_collection(
        name="lecture_docs"
    )

    for i, chunk in enumerate(chunks):

        embedding = model.encode(chunk).tolist()

        collection.add(
            ids=[str(i)],
            embeddings=[embedding],
            documents=[chunk]
        )

    print("Vector database created with", len(chunks), "chunks")


if __name__ == "__main__":

    print("Loading PDF...")
    pdf_text = load_pdf("data/lecture.pdf")

    print("Transcribing audio...")
    audio_text = transcribe_audio("data/lecture_audio.mp3")

    combined_text = pdf_text + audio_text

    print("Chunking text...")
    chunks = chunk_text(combined_text)

    print("Creating vector database...")
    create_vector_db(chunks)
