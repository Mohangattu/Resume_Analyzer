# 📄 Resume Copilot

An AI-powered resume analyzer built with LangChain, Groq, and Streamlit. Upload your resume PDF, enter a target job role, and get an ATS score, skill gap analysis, career suggestions, and an interactive chat powered by RAG.

---

## Features

- **ATS Score** — compares your resume skills against role-specific required skills
- **Skill Gap Analysis** — shows matched and missing skills side by side
- **Career Suggestions** — personalized learning roadmap, project ideas, and resume tips
- **Resume Chat** — ask anything about your resume using RAG with conversational memory
- **MultiQueryRetriever** — generates multiple query variations for better retrieval
- **FlashrankRerank** — re-ranks retrieved chunks for higher answer precision

---

## Project Structure

```
resume analyzer/
│
├── app.py              # Streamlit UI
├── analyzer.py         # Skill extraction, ATS scoring, suggestions (LLM)
├── rag.py              # Vectorstore, RAG chain, conversational memory
├── prompts.py          # Shared prompt templates
├── requirements.txt    # Python dependencies
├── .env                # API keys (not committed)
│
├── uploads/            # Uploaded PDFs (auto-created)
└── chroma_db/          # Chroma vectorstore (auto-created)
```

---

## Setup

**1. Clone the repo**
```bash
git clone <your-repo-url>
cd "resume analyzer"
```

**2. Install dependencies**
```bash
pip install -r reqiurements.txt
```

**3. Add your API key**

Create a `.env` file in the project root:
```
GROQ_API_KEY=your_groq_api_key_here
```

Get a free API key at [console.groq.com](https://console.groq.com)

**4. Run the app**
```bash
streamlit run app.py
```

---

## How It Works

1. Upload your resume PDF
2. Enter the target job role (e.g. `AI Engineer`, `Data Scientist`)
3. The app extracts your skills using an LLM
4. Required skills for the role are generated dynamically via the LLM
5. ATS score is calculated based on skill overlap
6. A RAG pipeline indexes your resume into a Chroma vectorstore
7. Ask follow-up questions in the chat — answers are grounded in your resume

---

## Tech Stack

| Component | Library |
|---|---|
| UI | Streamlit |
| LLM | Groq (llama-3.3-70b-versatile) |
| Embeddings | HuggingFace (BAAI/bge-small-en-v1.5) |
| Vectorstore | Chroma |
| RAG Framework | LangChain |
| Reranking | FlashRank |
| PDF Loader | PyPDF |

---

## Environment Variables

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | Your Groq API key |
