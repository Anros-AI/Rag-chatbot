# RAG Chatbot with PDF and Audio

This project implements a **local Retrieval-Augmented Generation (RAG) chatbot** that can answer questions using information extracted from a **PDF document and an audio lecture**. The system transcribes the audio, combines it with the PDF content, stores the knowledge in a vector database, and allows users to ask questions using a local Large Language Model.

The chatbot retrieves the most relevant information from the stored content and sends it to the language model to generate accurate answers.

---

## Features

* Extract text from PDF documents
* Transcribe audio lectures using Whisper
* Split large text into manageable chunks
* Generate embeddings using Sentence Transformers
* Store embeddings in ChromaDB vector database
* Retrieve relevant context for user questions
* Generate answers using a local LLM through LM Studio
* Fully local AI pipeline (no cloud required)

---

## Project Architecture

PDF + Audio Lecture
↓
Whisper Transcription
↓
Text Chunking
↓
Embeddings (Sentence Transformers)
↓
ChromaDB Vector Database
↓
Retriever
↓
LLM via LM Studio (Gemma 3)
↓
Answer to User

---

## Project Structure

```
rag-chatbot/
│
├── data/
│   ├── lecture.pdf
│   └── lecture_audio.mp3
│
├── ingest.py
├── chatbot.py
├── rag_pipeline.py
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository

```bash
git clone <your-repo-url>
cd rag-chatbot
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Setup LM Studio

Install and run **LM Studio**.

1. Download and load a model (for example: `google/gemma-3-4b`)
2. Open **Local Server**
3. Start the server

The API endpoint should be:

```
http://localhost:1234/v1
```

---

## Create the Vector Database

Run the ingestion script to process the PDF and audio files.

```bash
python3 ingest.py
```

This will:

* Extract text from the PDF
* Transcribe the audio lecture
* Chunk the text
* Create embeddings
* Store them in ChromaDB

---

## Run the Chatbot

Start the chatbot with:

```bash
python3 chatbot.py
```

Example:

```
Ask a question: What is discussed in the lecture?
```

The chatbot retrieves the most relevant chunks from the vector database and sends them to the LLM to generate the answer.

---

## Technologies Used

* Python
* Whisper (audio transcription)
* Sentence Transformers (embeddings)
* ChromaDB (vector database)
* LangChain text splitter
* LM Studio
* Gemma 3 LLM

---

## Challenges Faced

During this project, I learned how to build a **local Retrieval-Augmented Generation (RAG) system** that combines multiple AI tools together. I gained hands-on experience working with Whisper for audio transcription, Sentence Transformers for generating embeddings, and ChromaDB for storing and retrieving vector data. I also learned how to connect a local large language model through LM Studio and integrate it with a Python application to answer questions based on PDF and audio content.

One of the main challenges I faced was configuring the vector database correctly and ensuring persistence so that the chatbot could retrieve stored data. Another challenge was connecting the chatbot to the local API endpoint of LM Studio and identifying the correct model name. Debugging errors such as missing collections and connection issues helped me better understand how each component of the RAG pipeline works together.

---

## Future Improvements

* Add a web interface using Streamlit
* Support multiple documents
* Add conversation memory
* Improve document chunking and retrieval
* Deploy the system as a containerized application

---

## Author

Roshan
