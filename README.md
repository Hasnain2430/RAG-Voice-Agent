# RAG Voice Agent

A voice-enabled AI agent that answers questions from a custom knowledge base using RAG (Retrieval-Augmented Generation) with multi-model comparison and quality ranking.

## Features

- **Multi-Model Comparison**: Get answers from 3 different LLMs simultaneously:
  - Google Gemini
  - Moonshot Kimi
  - DeepSeek
- **Response Quality Scoring & Ranking**: Each response is scored and ranked automatically
- **Streaming Responses**: LLM responses stream in real-time via SSE as each model finishes
- **Response Time Comparison**: Visual bar chart comparing how fast each model responded
- **Voice Input**: Live speech-to-text transcription (Web Speech API)
- **Voice Output**: Listen to responses via text-to-speech (Edge TTS)
- **RAG Pipeline**: Answers grounded in a vector knowledge base (Pinecone)
- **Conversation Memory**: Maintains context within a session

## Architecture

```
User Query → Text / Voice Input
                  ↓
        RAG Pipeline (Pinecone)
              ↓ (retrieve context)
  ┌───────────┼───────────┐
  ↓           ↓           ↓
Gemini      Kimi      DeepSeek   ← parallel, streamed to UI
  ↓           ↓           ↓
  └───────────┴───────────┘
              ↓
    Quality Scoring & Ranking
              ↓
    Edge TTS → Audio Response
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| Frontend | React + Vite + Tailwind CSS |
| Backend API | FastAPI |
| Speech-to-Text | Web Speech API (browser) |
| Text-to-Speech | Edge TTS (Microsoft) |
| Vector Database | Pinecone |
| Embeddings | Sentence Transformers (all-MiniLM-L6-v2) |
| LLMs | Gemini, Kimi, DeepSeek |

## Quick Start

### 1. Clone and Setup

```bash
git clone https://github.com/Hasnain2430/RAG-Voice-Agent.git
cd RAG-Voice-Agent
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

### 2. Configure API Keys

Create a `.env` file in the project root (copy from `.env.example`) and add your keys. **Do not commit `.env` — it contains secrets.**

```env
PINECONE_API_KEY=your-pinecone-key
GEMINI_API_KEY=your-gemini-key
KIMI_API_KEY=your-kimi-key
DEEPSEEK_API_KEY=your-deepseek-key
```

### 3. Run the Application

1. Start the backend:
   ```bash
   python run_api.py
   ```
2. In a second terminal, start the frontend:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
3. Open http://localhost:5173 in your browser.

## Project Structure

```
├── backend/
│   └── api.py                     # FastAPI endpoints (query, stream, TTS)
├── frontend/
│   └── src/App.tsx                # React UI
├── app/
│   ├── services/
│   │   ├── llm_base.py           # LLM base class
│   │   ├── gemini_service.py     # Gemini integration
│   │   ├── kimi_service.py       # Kimi integration
│   │   ├── deepseek_service.py   # DeepSeek integration
│   │   ├── llm_orchestrator.py   # Parallel LLM execution
│   │   ├── retrieval_service.py  # Pinecone retrieval
│   │   ├── rag_pipeline.py       # Complete RAG pipeline
│   │   └── text_to_speech.py     # Edge TTS
│   └── utils/
│       └── config.py             # Configuration
├── scraper/                       # Data ingestion pipeline
├── data/                          # Knowledge base data
├── run_api.py                     # Backend entry point
├── requirements.txt
└── README.md
```

## Bonus Features

| Feature | Status |
|---------|--------|
| Response quality scoring/ranking between models | ✅ |
| Conversation memory within session | ✅ |
| Streaming responses for better UX | ✅ |
| Response time comparison display | ✅ |

## Cost Estimate

**Total: $0** (using free tiers)

| Service | Cost |
|---------|------|
| Pinecone | Free (100K vectors) |
| Gemini API | Free tier |
| Kimi API | Free tier |
| DeepSeek API | Free tier |
| Edge TTS | Free |

## API Key Sources

| API | Get Key From |
|-----|--------------|
| Pinecone | [pinecone.io](https://www.pinecone.io/) |
| Gemini | [aistudio.google.com](https://aistudio.google.com/) |
| Kimi | [NVIDIA NIM](https://build.nvidia.com) (moonshotai/kimi-k2.5) |
| DeepSeek | [platform.deepseek.com](https://platform.deepseek.com/) |

## License

MIT License
