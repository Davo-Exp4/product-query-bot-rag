# Product-Query Bot via RAG Pipeline

A microservice that implements a multi-agent RAG (Retrieval-Augmented Generation) pipeline to answer user questions about products using semantic search and LLM generation.

## 🏗️ Architecture

This project implements a multi-agent system with clean separation of concerns:

- **Retriever Agent**: Handles semantic document retrieval from vector store
- **Responder Agent**: Compiles generation logic using retrieved context
- **RAG Pipeline**: Orchestrates the flow from query to response
- **API Layer**: FastAPI endpoint for receiving user queries

## 🚀 Features

- **Multi-Agent Architecture**: Built with LangGraph framework
- **Semantic Search**: ChromaDB vector store with OpenAI embeddings
- **Clean Code**: Modular design with comprehensive testing
- **Docker Support**: Containerized deployment
- **Configuration Management**: Environment-based configuration

## 📋 Requirements

- Python 3.9+
- OpenAI API Key
- Docker

## 🛠️ Setup

### 1. Clone the repository

```bash
git clone https://github.com/Davo-Exp4/product-query-bot-rag.git
cd product-query-bot-rag
```

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### 4. Environment configuration

```bash
cp .env.example .env
# Edit .env with your OpenAI API key
```

### 5. Initialize the vector store

```bash
python scripts/initialize_documents.py
```

### 6. Run the application

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

## 🧪 Testing

Run unit tests:

```bash
pytest tests/unit/
```

Run integration tests:

```bash
pytest tests/integration/
```

Run all tests with coverage:

```bash
pytest --cov=src tests/
```

## 🐳 Docker

Build and run with Docker:

```bash
docker-compose up --build
```

## 📖 API Usage

## 🔧 Configuration

Key configuration options in `.env`:

- `OPENAI_API_KEY`: Your OpenAI API key
- `TOP_K_DOCUMENTS`: Number of documents to retrieve (default: 3)
- `LLM_MODEL`: OpenAI model to use (default: gpt-4o)
- `LLM_TEMPERATURE`: Generation temperature (default: 0.1)

## 📁 Project Structure

```
src/
├── api/           # FastAPI application and routes
├── agents/        # Multi-agent implementation
├── core/          # Core business logic and RAG pipeline
├── models/        # Pydantic schemas and data models
├── services/      # External service integrations
└── utils/         # Utility functions

tests/
├── unit/          # Unit tests
└── integration/   # Integration tests

data/
└── documents/     # Sample product documents

scripts/           # Utility scripts
docs/             # Documentation
```

## 🎯 Technical Highlights

- **RAG Implementation**: Proper retrieval + generation flow with hallucination prevention
- **Multi-Agent Design**: Clean separation using LangGraph framework
- **Vector Search**: Semantic similarity using OpenAI embeddings
- **Production Ready**: Docker, testing, configuration management
- **Clean Code**: Type hints, documentation, modular architecture

## 🤝 Contributing

This is a technical assessment project. For questions or feedback, please contact the development team.
