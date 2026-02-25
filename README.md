# 📘 AI Handbook Generator

> **Transform any PDF into a comprehensive 20,000+ word handbook using AI**

An AI-powered application that uses **OpenAI GPT-4o-mini**, **TF-IDF retrieval** (local RAG), and the **AgentWrite / LongWriter** pipeline to generate structured, long-form handbooks from uploaded PDF documents — all through a simple Gradio chat interface.

---

## ✨ Features

- 📄 **PDF Upload & Processing** — Extract text from any PDF with intelligent cleaning
- 💬 **RAG-Powered Chat** — Ask questions about your document with context-aware responses
- 📖 **Handbook Generation** — Generate 20,000+ word handbooks using the AgentWrite pipeline
- 📊 **Progress Tracking** — Real-time progress updates during generation
- ⬇️ **Markdown Download** — Download your handbook as a `.md` file
- 🔍 **Local TF-IDF Search** — Fast, offline document indexing with zero API calls
- 💾 **Optional Supabase** — Persistent storage with graceful in-memory fallback

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────┐
│                 Gradio UI                    │
│          (Upload / Chat / Generate)          │
└───────┬───────────────┬──────────────┬───────┘
        │               │              │
  pdf_processor    rag_engine     handbook_generator
   (pdfplumber)    (TF-IDF)       (AgentWrite)
        │            │    │          │
        │            ▼    ▼          ▼
        │        Local         OpenAI API
        │        TF-IDF        (GPT-4o-mini)
        │        Index
        │            │              │
        └────────────┴──────┬───────┘
                            │
                    ┌───────▼───────┐
                    │    db.py      │
                    │  (Supabase /  │
                    │  In-Memory)   │
                    └───────────────┘
```

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Frontend** | [Gradio](https://gradio.app/) | Chat interface with file upload, tabs, and progress tracking |
| **LLM** | [OpenAI GPT-4o-mini](https://platform.openai.com/) | Planning, section writing, and chat responses |
| **RAG System** | [scikit-learn TF-IDF](https://scikit-learn.org/) | Local text indexing and similarity search — no API calls needed |
| **PDF Processing** | [pdfplumber](https://github.com/jsvine/pdfplumber) | Text extraction from PDF files |
| **Database** | [Supabase](https://supabase.com/) (optional) | Document metadata, chat history, and handbook storage |
| **Long-form Generation** | AgentWrite / LongWriter | Divide-and-conquer pipeline for 20K+ word output |

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+**
- **OpenAI API key** (paid) — from [platform.openai.com](https://platform.openai.com)
- **Supabase project** — from [supabase.com](https://supabase.com) *(optional, for persistence)*

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/ai-handbook-generator.git
cd ai-handbook-generator
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment

```bash
cp .env.example .env
```

Edit `.env` and add your API key:

```env
# Required
OPENAI_API_KEY=your-openai-api-key

# Optional (for persistent storage)
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your-supabase-service-role-key
```

### 4. Run the Application

```bash
python app.py
```

Open **http://localhost:7860** in your browser.

---

## 📖 Usage Guide

### Step 1: Upload PDF
Navigate to the **Upload PDF** tab and upload your document. The text is extracted locally using pdfplumber and indexed using TF-IDF — no API calls are made during this step.

### Step 2: Chat (Optional)
Switch to the **Chat** tab to ask questions about the document. The system retrieves relevant context from the TF-IDF index and uses GPT-4o-mini to generate responses.

### Step 3: Generate Handbook
Go to the **Generate Handbook** tab:
- Set the target word count (default: 20,000)
- Set the number of sections (default: 25)
- Click **Generate Handbook**

The generation process takes several minutes as it writes each section sequentially.

---

## 📁 Project Structure

```
ai-handbook-generator/
├── app.py                  # Gradio UI and application entry point
├── config.py               # Centralized configuration from .env
├── pdf_processor.py        # PDF text extraction and cleaning
├── rag_engine.py           # Local TF-IDF RAG engine
├── handbook_generator.py   # AgentWrite pipeline for long-form generation
├── db.py                   # Database layer (Supabase / in-memory fallback)
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── .gitignore              # Git ignore rules
├── LICENSE                 # MIT License
└── README.md               # This file
```

---

## ⚙️ Configuration Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | *required* | OpenAI API key (paid plan) |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI API endpoint |
| `LLM_MODEL` | `gpt-4o-mini` | LLM model name |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model (for future use) |
| `EMBEDDING_DIM` | `1536` | Embedding dimensions |
| `SUPABASE_URL` | *(optional)* | Supabase project URL |
| `SUPABASE_KEY` | *(optional)* | Supabase service role key |
| `HANDBOOK_TARGET_WORDS` | `20000` | Default target word count |
| `HANDBOOK_SECTIONS` | `25` | Default number of sections |
| `APP_PORT` | `7860` | Gradio server port |

---

## 🗄️ Supabase Schema (Optional)

If you want persistent storage, create these tables in your Supabase SQL editor:

```sql
-- Documents table
CREATE TABLE documents (
    id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    filename TEXT NOT NULL,
    text_content TEXT,
    status TEXT DEFAULT 'uploaded',
    created_at TIMESTAMPTZ DEFAULT now()
);

-- Chat history
CREATE TABLE chat_history (
    id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    document_id UUID REFERENCES documents(id),
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT now()
);

-- Generated handbooks
CREATE TABLE handbooks (
    id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    document_id UUID REFERENCES documents(id),
    title TEXT,
    content TEXT,
    word_count INTEGER,
    created_at TIMESTAMPTZ DEFAULT now()
);
```

---

## 🧩 Key Concepts

### AgentWrite / LongWriter Pipeline

The handbook generation uses a three-phase approach:

1. **Planning Phase** — The LLM analyzes the source document and creates a structured outline with section headings, word counts, and key points
2. **Writing Phase** — Each section is written sequentially, with RAG context retrieval and awareness of previously written content for coherence
3. **Assembly Phase** — All sections are combined into a single Markdown document with proper formatting

### Local TF-IDF RAG

Instead of using cloud-based vector databases, this project uses a fully local RAG approach:

- **Indexing**: Text is split into overlapping chunks and indexed using scikit-learn's TF-IDF vectorizer with bigrams
- **Retrieval**: Queries are matched against chunks using cosine similarity
- **Benefit**: Zero API calls for indexing — instant, offline, and no rate limit issues

---

## 🐛 Challenges & Solutions

This section documents the real issues encountered during development and how they were resolved.

### 1. Gradio 6.x Compatibility
| | |
|---|---|
| **Problem** | `TypeError: Chatbot.__init__() got an unexpected keyword argument 'type'`. Gradio 6.x removed the `type` and `placeholder` parameters from `gr.Chatbot`. |
| **Solution** | Removed unsupported parameters. Switched chat history format to the `messages` dictionary format (`{"role": ..., "content": ...}`) which is the default in Gradio 6.6.0. |

### 2. Unicode Encoding Error on Windows
| | |
|---|---|
| **Problem** | `UnicodeEncodeError` when printing ✓ and ✗ symbols on Windows terminal (cp1252 encoding). |
| **Solution** | Replaced Unicode symbols with ASCII equivalents (`YES`/`NO`) in `config.py`. |

### 3. API Provider Iterations
| | |
|---|---|
| **Problem** | Originally built for xAI Grok API, which ran out of credits. Switched to Google Gemini free tier, which hit strict rate limits (`limit: 0` on daily quota, 15 RPM). |
| **Solution** | Switched to **paid OpenAI API** (`gpt-4o-mini`) which has generous rate limits and native Python SDK support. No compatibility layer needed. |

### 4. LightRAG Network Timeout (WinError 10060)
| | |
|---|---|
| **Problem** | LightRAG makes dozens of concurrent API calls during document indexing (entity extraction + embeddings for every chunk). This overwhelmed the network connection, causing `[WinError 10060] A connection attempt failed because the connected party did not properly respond after a period of time`. Retries and chunking didn't help because even individual LightRAG `ainsert` calls make multiple concurrent sub-requests internally. |
| **Solution** | **Replaced LightRAG entirely** with a local TF-IDF RAG engine using scikit-learn. Document indexing is now 100% offline — zero API calls needed. Only chat and handbook generation make (single, sequential) API calls. |

### 5. Supabase Connection Timeout
| | |
|---|---|
| **Problem** | Same `WinError 10060` timeout when saving document text to Supabase (large payload over slow/restricted network). |
| **Solution** | Made Supabase optional. When credentials are not set, the app uses an **in-memory storage fallback** (`db.py`). Added graceful error handling so DB failures don't crash the upload flow. |

### 6. JSON Parsing Error in Handbook Generation
| | |
|---|---|
| **Problem** | `KeyError: '\n  "title"'` during handbook plan generation. Python's `.format()` interpreted the JSON schema example `{"title": ...}` in the system prompt as format placeholders instead of literal text. |
| **Solution** | Escaped all literal curly braces in the prompt template by doubling them (`{{` and `}}`). Also added robust multi-strategy JSON parsing: strip markdown fences → try direct parse → regex extract `{...}` as fallback. |

---
<img width="1366" height="768" alt="Screenshot (17)" src="https://github.com/user-attachments/assets/1c870d41-42ad-41f2-8fa5-93faf651f9ba" />
<img width="1366" height="768" alt="Screenshot (16)" src="https://github.com/user-attachments/assets/7389ea54-3fa4-4df9-aaa2-8375bc365393" />
<img width="1366" height="768" alt="Screenshot (15)" src="https://github.com/user-attachments/assets/99f6b508-9dc8-415c-911a-d7cc6acbf839" />

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.


