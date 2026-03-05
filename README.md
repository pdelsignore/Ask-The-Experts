# Ask The Experts

AI-powered Q&A app that answers questions using wisdom from 300+ expert interviews on Lenny's Podcast. Ask anything about product management, leadership, growth, or strategy and get detailed, attributed answers.

## Setup

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Add your API key**
   ```bash
   cp .env.example .env
   # Edit .env and add your ANTHROPIC_API_KEY
   ```

3. **Ingest transcripts** (one-time, runs locally)
   ```bash
   python -m app.ingest
   ```

4. **Start the server**
   ```bash
   uvicorn app.main:app --reload
   ```

5. **Open** [http://localhost:8000](http://localhost:8000)

## How It Works

- Transcripts are parsed, chunked, and embedded locally using ChromaDB (free, no API calls)
- When you ask a question, relevant chunks are retrieved via semantic search
- Claude 3.5 Haiku synthesizes an answer with expert attributions and direct quotes
- Only cost: Anthropic API calls (~fractions of a cent per question)
