# Semantic QA System with Multi-Agent Architecture

A sophisticated question-answering system that combines semantic search, multi-agent processing, and conversation memory using Qdrant vector database and OpenAI's language models.

## Features

- **Multi-Agent Workflow**: Research → Analysis → Synthesis → Validation pipeline
- **Semantic Search**: Qdrant vector database for efficient document retrieval
- **Conversation Memory**: Per-session memory that persists during runtime
- **DeepEval Testing**: Comprehensive evaluation with multiple metrics
- **REST API**: FastAPI backend with session support
- **CLI Interface**: Command-line interface with session memory
- **Frontend**: React-based web interface

## Architecture

### Agents
- **Research Agent**: Retrieves relevant context using Qdrant vector search
- **Analysis Agent**: Analyzes and extracts insights from retrieved context
- **Synthesis Agent**: Synthesizes information into coherent answers
- **Validation Agent**: Validates answers for accuracy and completeness

### Vector Storage
- **Qdrant**: Embedded vector database for document and conversation storage
- **Persistent Storage**: Local file-based storage with automatic indexing
- **Session Management**: Conversation memory with session_id filtering

## Setup

### Prerequisites
- Python 3.8+
- Node.js (for frontend)
- OpenAI API key

### Installation

1. **Clone the repository**:
```bash
git clone <your-repo-url>
cd semantic_qa
```

2. **Set up Python environment**:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

3. **Set environment variables**:
```bash
export OPENAI_API_KEY="your-openai-api-key"
```

4. **Set up frontend** (optional):
```bash
cd semantic-qa-frontend
npm install
```

## Usage

### CLI Interface
```bash
# Basic usage
python app.py

# With session memory
python app.py --session-id my-session
```

### API Server
```bash
# Start the FastAPI server
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

### Frontend
```bash
cd semantic-qa-frontend
npm start
```

### API Endpoints

#### POST /ask
Send questions to the system with optional session memory.

**Request**:
```json
{
  "query": "What are sharks?",
  "session_id": "optional-session-id"
}
```

**Response**:
```json
{
  "answer": "Sharks are a group of elasmobranch cartilaginous fish...",
  "validation": "Validation analysis...",
  "relevant_context": ["retrieved chunks..."],
  "session_id": "session-id"
}
```

## Testing

### DeepEval Tests
Run comprehensive evaluation tests:
```bash
python test_with_deepeval.py
```

**Metrics**:
- Faithfulness: Measures if the answer aligns with the context
- Relevancy: Measures if the answer is relevant to the question
- Contextual Precision: Measures precision of retrieved context
- Contextual Recall: Measures recall of retrieved context

### Test Results
Results are saved to `deepeval_results.json` with detailed metrics for each test case.

## Configuration

### Vector Database
- **Location**: Configured in `api.py` and `app.py`
- **Collections**: 
  - `knowledge_chunks`: Document embeddings
  - `conversations`: Conversation memory
- **Persistence**: Local file storage with automatic reindexing

### Memory Management
- **Session Memory**: Cleared on server restart (configurable)
- **Document Memory**: Persists across restarts
- **Reindexing**: Delete `qdrant_data/` and `qdrant_data_cli/` to reindex after changing `context.txt`

## Project Structure

```
semantic_qa/
├── modules/
│   ├── agents.py          # Multi-agent workflow
│   ├── embedder.py        # Text embedding
│   ├── gpt_answer.py      # Answer generation
│   ├── retriever.py       # Vector search
│   └── vectorstore.py     # Qdrant wrapper
├── semantic-qa-frontend/  # React frontend
├── api.py                 # FastAPI server
├── app.py                 # CLI interface
├── app_multi_agent.py     # Multi-agent CLI
├── test_with_deepeval.py  # Evaluation tests
├── context.txt           # Knowledge base
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## Development

### Adding New Content
1. Update `context.txt` with new information
2. Delete `qdrant_data/` and `qdrant_data_cli/` directories
3. Restart the application to reindex

**Note**: The current knowledge base (`context.txt`) contains the Wikipedia article on sharks. To use different content, replace the contents of `context.txt` and follow the reindexing steps above.

### Extending Agents
Modify `modules/agents.py` to add new agent types or modify existing workflows.

### Custom Metrics
Add new DeepEval metrics in `test_with_deepeval.py` for additional evaluation criteria.

## Performance

- **Embedding Model**: OpenAI text-embedding-3-small
- **LLM**: GPT-3.5-turbo (configurable)
- **Vector Search**: Qdrant with cosine similarity
- **Memory**: Per-session conversation storage

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

[Add your license here]

## Acknowledgments

- OpenAI for language models
- Qdrant for vector database
- DeepEval for evaluation framework
- FastAPI for web framework 