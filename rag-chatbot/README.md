# DocChat — RAG PDF Chatbot

A production-ready Retrieval-Augmented Generation (RAG) PDF chatbot built with Streamlit, LangChain, and Google Gemini.

## 🚀 Architecture
DocChat works in two distinct phases to provide accurate, context-aware answers:

1. **Indexing Phase**:
   - **Parsing**: Extracts raw text from uploaded PDF files using `pdfplumber`.
   - **Chunking**: Splits the text into small, overlapping fragments using a Recursive Character Text Splitter to preserve local context.
   - **Embedding**: Converts text chunks into 384-dimensional semantic vectors using the `all-MiniLM-L6-v2` model.
   - **Vector Storage**: Stores vectors in a high-performance FAISS index for instant similarity searching.

2. **Querying Phase**:
   - **Retrieval**: When you ask a question, it is embedded and used to search the FAISS index for the most relevant document chunks.
   - **Generation**: The retrieved chunks and your chat history are sent to Google Gemini 1.5 Flash, which generates a precise answer based **only** on the provided context.

## 🛠️ Tech Stack
- **Frontend**: [Streamlit](https://streamlit.io/)
- **PDF Processing**: [pdfplumber](https://github.com/jsvine/pdfplumber)
- **embeddings**: [Sentence-Transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`)
- **Vector Database**: [FAISS](https://github.com/facebookresearch/faiss)
- **LLM**: [Google Gemini 1.5 Flash](https://ai.google.dev/)
- **Orchestration**: [LangChain](https://www.langchain.com/)

## ⚙️ Setup Instructions

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd rag-chatbot
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment
- Copy `.env.example` to `.env`:
  ```bash
  cp .env.example .env
  ```
- Open `.env` and add your **GEMINI_API_KEY**. You can get one for free at [Google AI Studio](https://aistudio.google.com/).

### 4. Run the App
```bash
streamlit run app.py
```

## ✨ Features
- **Multi-turn Chat Memory**: Remembers the last 3 turns of your conversation for follow-up questions.
- **Source Chunk Citations**: Transparently shows exactly which parts of the document were used to generate each answer.
- **Instant Document Summary**: Automatically generates a 5-bullet summary upon upload.
- **FAISS Vector Search**: Industry-standard similarity search for lightning-fast retrieval.
- **Gemini-Powered Neural Answers**: High-quality, human-like responses that strictly follow your document's content.
