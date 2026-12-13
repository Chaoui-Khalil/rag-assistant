# PDF RAG Assistant

<p align="center">
  <a href="https://rag-assistant-iykitqr3jqo6scf2wehkci.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀_LIVE_DEMO-Try_the_App-brightgreen?style=for-the-badge" alt="Live Demo"/>
  </a>
</p>

<p align="center">
  <strong>👉 Try the application:</strong>
  <a href="https://rag-assistant-iykitqr3jqo6scf2wehkci.streamlit.app/">PDF RAG Assistant – Live Demo</a>
</p>

An intelligent PDF question-answering assistant powered by Retrieval-Augmented Generation (RAG), multilingual embeddings, ChromaDB, and Google Gemini.

## Features

- **Multiple PDF uploads:** Import and index several PDF documents.
- **PDF text extraction:** Extract text from PDF pages using PyMuPDF.
- **Text preprocessing:** Clean extracted text and split it into overlapping chunks.
- **Multilingual semantic search:** Generate embeddings using `paraphrase-multilingual-MiniLM-L12-v2`.
- **Vector database:** Store and search document embeddings using ChromaDB.
- **Semantic retrieval:** Retrieve relevant passages based on the user's question.
- **Document filtering:** Search across all indexed documents or select specific PDFs.
- **AI-powered answers:** Use Google Gemini to generate answers based on retrieved context.
- **Source references:** Display the source document and page numbers used to generate an answer.
- **Hallucination reduction:** If no sufficiently relevant passage is retrieved, the application informs the user instead of generating an unsupported answer.

## Architecture

The application follows a Retrieval-Augmented Generation pipeline:

```mermaid
flowchart TD
    A[PDF Upload] --> B[Text Extraction]
    B --> C[Text Cleaning]
    C --> D[Chunking]
    D --> E[Embedding Generation]
    E --> F[(ChromaDB)]
    G[User Question] --> H[Query Embedding]
    H --> I[Semantic Retrieval]
    F --> I
    I --> J{Relevant Context Found?}
    J -- No --> K[Return No Relevant Information]
    J -- Yes --> L[Build Context and Prompt]
    L --> M[Google Gemini API]
    M --> N[Answer with Sources]
```

### RAG Pipeline

1. **Ingestion:** The application extracts text from uploaded PDF documents.
2. **Preprocessing:** Extracted text is cleaned and divided into chunks of approximately 500 words, with an overlap of 50 words.
3. **Embedding:** Each chunk is converted into a numerical vector using a multilingual Sentence Transformer model.
4. **Storage:** Chunks, embeddings and metadata are stored in ChromaDB.
5. **Retrieval:** The user's question is embedded and compared with stored document vectors.
6. **Generation:** Relevant passages are provided to Gemini as context.
7. **Response:** Gemini generates an answer based on the retrieved information, and the application displays its document and page references.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| PyMuPDF | PDF text extraction |
| Sentence Transformers | Text embeddings |
| ChromaDB | Vector database |
| Google Gemini API | Answer generation |
| Google Gen AI SDK | Gemini API integration |
| PyTorch | Deep learning backend |
| RAGAS | Planned RAG evaluation |

## Project Structure

```text
rag-assistant/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── ingestion/
│   │   ├── pdf_loader.py
│   │   └── pipeline.py
│   │
│   ├── preprocessing/
│   │   ├── text_cleaner.py
│   │   └── chunker.py
│   │
│   ├── embeddings/
│   │   └── embedder.py
│   │
│   ├── retrieval/
│   │   ├── retriever.py
│   │   └── vector_store.py
│   │
│   └── generation/
│       ├── gemini_client.py
│       └── generator.py
│
├── vectorstore/
├── evaluation/
│   └── results/
├── tests/
│
├── app.py
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Chaoui-Khalil/rag-assistant.git
cd rag-assistant
```

### 2. Create a virtual environment

**Windows:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure the Gemini API key

Get a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

The `.env` file must never be committed to Git.

### 5. Run the application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

## How to Use

1. Open the application in your browser.
2. Upload one or more PDF documents.
3. Click **Import Documents** to extract, process and index the files.
4. Choose whether to search across all indexed documents or select specific documents.
5. Enter a question about the uploaded content.
6. Click **Send Question**.
7. Read the generated answer and consult the displayed source documents and page references.

## Configuration

The main configuration is managed in `config.py`.

The Gemini model and API key are configured separately from the retrieval and embedding components.

The embedding model is:

```text
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

It supports semantic retrieval across multiple languages, which is useful when questions and PDF documents are written in different languages.

## Current Limitations

- Answer quality depends on PDF text extraction and retrieval relevance.
- Scanned PDFs requiring OCR are not currently supported by the basic text extraction pipeline.
- Gemini API usage is subject to the provider's quotas and rate limits.
- The current application uses a local persistent ChromaDB database.
- The current version is a functional prototype and does not yet implement user authentication or isolated storage for multiple users.
- Retrieval distance thresholds are experimental and may require calibration for different document collections.

## Future Improvements

- Deploy the application to a public hosting platform.
- Add user authentication and document isolation.
- Improve PDF processing and add OCR support for scanned documents.
- Implement RAG evaluation using RAGAS.
- Compare retrieval and generation quality across different models.
- Improve document management and retrieval performance.
- Add conversation history and a more advanced user interface.

## Security

- Never publish API keys or `.env` files.
- Do not upload confidential documents to third-party services without authorization.
- Retrieved document content is sent to the Gemini API for answer generation.
- A production deployment should implement proper user isolation, storage management and access controls.

## License

Choose and add an appropriate open-source license before allowing others to reuse or redistribute this project.
