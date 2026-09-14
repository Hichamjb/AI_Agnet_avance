# 🤖 AI_Agnet_avance

An advanced AI agent built with **LangGraph**, **MCP (Model Context Protocol)**, **RAG**, and **long-term memory** for travel planning and intelligent assistance.

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-green)](https://langchain-ai.github.io/langgraph/)
[![MCP](https://img.shields.io/badge/MCP-Model%20Context%20Protocol-purple)](https://modelcontextprotocol.io/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Persistence-336791?logo=postgresql)](https://www.postgresql.org/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-FF6B6B)](https://www.trychroma.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📋 Table of Contents

- [About](#-about)
- [Key Features](#-key-features)
- [Architecture](#-architecture)
- [Long-Term Memory & RAG](#-long-term-memory--rag)
- [MCP Servers](#-mcp-servers)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Prerequisites](#-prerequisites)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [Usage](#-usage)
- [Roadmap](#-roadmap)
- [Contributing](#-contributing)
- [License](#-license)
- [Contact](#-contact)

---

## 📖 About

**AI_Agnet_avance** (formerly *Trip_Agnet_avance*) is an intelligent conversational agent designed to automate travel planning and decision assistance. It combines the power of **LangGraph** for orchestration, a **Gemini LLM** for reasoning, **MCP servers** for external tool access, a **long-term memory** system, and a **RAG** module for querying custom documents. The goal is to provide a reliable, contextual, and scalable assistant capable of handling complex requests while retaining user history and preferences.

---

## ✨ Key Features

- **Multi-step travel planning** – Destinations, dates, transportation, accommodation, activities, restaurants, and budget.
- **Dynamic MCP tool discovery** – Web search, weather, content fetching, memory, and RAG.
- **Long-term memory** – Over 20 types of memories (preferences, profile, goals, decisions, etc.).
- **Built-in RAG** – Ingestion of PDF, DOCX, TXT, MD, CSV documents with similarity-based querying.
- **PostgreSQL persistence** – Conversation history via `AsyncPostgresSaver`.
- **Multilingual** – The agent responds in the user's language.
- **Reliability** – No fabricated information; clear distinction between confirmed data and estimates.

---

## 🏗️ Architecture

The agent follows a **LangGraph** workflow:

```
START → agent → tools_condition → tools → agent → END
```

Each `agent` node invokes the LLM with bound tools. MCP tools are loaded dynamically at startup.

```mermaid
flowchart TD
    U[User] --> A[LangGraph Agent]
    A --> LLM[Gemini LLM]
    A --> MCP[MCP Servers]
    MCP --> T1[Tavily Search]
    MCP --> T2[Weather]
    MCP --> T3[Web Fetch]
    MCP --> T4[Memory & RAG]
    T4 --> PG[(PostgreSQL)]
    T4 --> CH[(ChromaDB)]
    A --> CP[PostgreSQL Checkpointer]
```

---

## 🧠 Long-Term Memory & RAG

The **Memory-RAG** server exposes three main tools:

| Tool | Description |
|------|-------------|
| `search_rag` | Search within uploaded documents (filtered by `thread_id`) |
| `memory_search` | Search long-term memories (filtered by type) |
| `memory_save` | Save durable information about the user |

**Supported memory types**: `semantic`, `fact`, `episodic`, `event`, `preference`, `profile`, `procedural`, `skill`, `rule`, `entity`, `relationship`, `task`, `goal`, `plan`, `decision`, `working`, `conversation`, `summary`, `reflection`, `intuition`, `auto`.

The RAG module chunks documents into **900-character** segments with **150-character** overlap, then indexes them into **ChromaDB** using Google embeddings (`gemini-embedding-001`).

---

## 🔌 MCP Servers

| Server | Transport | Command | Description |
|--------|-----------|---------|-------------|
| `tavily-mcp` | stdio | `npx -y tavily-mcp@latest` | Web search via Tavily (15 results max, images included) |
| `weather` | stdio | `mcp-server-weather` | Weather information |
| `web_fetch` | stdio | `python -m mcp_server_fetch` | Web content retrieval |
| `Long_memory` | SSE | `http://127.0.0.1:8001/sse` | Long-term memory and RAG |

---

## 🧰 Tech Stack

| Category | Technologies |
|----------|--------------|
| **Language** | Python 3.11+ |
| **Orchestration** | LangGraph, LangChain |
| **LLM** | Google Gemini (`gemini-3.5-flash-lite`) |
| **MCP** | `langchain_mcp_adapters` |
| **Database** | Async PostgreSQL (`AsyncPostgresSaver`) |
| **Vector Store** | ChromaDB |
| **Embeddings** | Google Gemini Embeddings |
| **Web Search** | Tavily |
| **Weather** | MCP Weather Server |

---

## 📁 Project Structure

```
AI_Agnet_avance/
├── backend/
│   ├── agent/            # Agent core (agent.py, state.py)
│   ├── app/              # Application (API/interface to come)
│   ├── config/           # Centralized configuration
│   ├── mcp_servers/      # MCP servers (servers.py, memory_recherch_server.py)
│   ├── memory/           # Long-term memory
│   ├── rag/              # RAG system
│   └── tools/            # Tools
├── .env.example
├── requirements.txt
├── README.md
└── LICENSE
```

---

## 📦 Prerequisites

- **Python** 3.11 or higher
- **Node.js** (for `npx tavily-mcp`)
- **PostgreSQL** (Render, Supabase, local, etc.)
- API Keys:
  - Google Gemini
  - Tavily
  - Weather
  - Google Maps (optional)

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/Hichamjb/AI_Agnet_avance.git
cd AI_Agnet_avance/backend
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate  # Linux / macOS
# .venv\Scripts\activate   # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and fill in the values:

```bash
cp .env.example .env
```

### 5. Start PostgreSQL

Ensure the database is accessible and `DATABASE_URL` is correctly configured.

### 6. Start the memory server

```bash
python -m mcp_servers.memory_recherch_server
```

### 7. Start the agent

```bash
python -m agent.agent
```

---

## ⚙️ Configuration

| Variable | Description | Required |
|----------|-------------|----------|
| `GROQ_API_KEY` | Groq API key | ✅ Yes |
| `GOOGLE_API_KEY` | Google Gemini API key | ✅ Yes |
| `TAVILY_API_KEY` | Tavily API key | Recommended |
| `WEATHER_API_KEY` | Weather API key | Recommended |
| `GOOGLE_MAPS_API_KEY` | Google Maps API key | Optional |
| `DATABASE_URL` | Async PostgreSQL URL | ✅ Yes |
| `MEMORY_SERVER_URL` | Memory server SSE URL | ✅ Yes |

**Example `.env` file:**

```env
GROQ_API_KEY=your_groq_key
GOOGLE_API_KEY=your_google_key
TAVILY_API_KEY=your_tavily_key
WEATHER_API_KEY=your_weather_key
GOOGLE_MAPS_API_KEY=your_maps_key
DATABASE_URL=postgresql+asyncpg://user:password@host:5432/dbname
MEMORY_SERVER_URL=http://127.0.0.1:8001/sse
```

---

## 🎮 Usage

### Python Example

```python
import asyncio
from agent.agent import build_trip_agent

async def main():
    agent = await build_trip_agent()
    config = {"configurable": {"thread_id": "user-123"}}
    result = await agent.ainvoke(
        {"messages": [("user", "Plan a 5-day trip to Rome in October.")]},
        config=config,
    )
    print(result["messages"][-1].content)

if __name__ == "__main__":
    asyncio.run(main())
```

### Example Request

> *"I want to go to Tokyo from November 10 to 17, 2025. Budget: €2500. I like culture, temples, and local cuisine. Can you propose a complete itinerary with accommodation and weather?"*

The agent will:
1. Search for flights and accommodations via Tavily.
2. Check the weather.
3. Query long-term memory for preferences.
4. Use RAG if documents are available.
5. Generate a structured response.

---

## 🗺️ Roadmap

- ✅ Agentic backend with LangGraph
- ✅ MCP integration (Tavily, Weather, Web Fetch)
- ✅ Long-term memory and RAG
- ✅ PostgreSQL persistence
- 🔲 REST API / FastAPI
- 🔲 Web interface (React / Next.js)
- 🔲 Multi-user authentication
- 🔲 Docker deployment & CI/CD
- 🔲 Automated tests and OpenAPI documentation

---

## 🤝 Contributing

Contributions are welcome! To propose an improvement:

1. Fork the project.
2. Create a branch (`git checkout -b feature/my-feature`).
3. Commit your changes (`git commit -m 'Add my feature'`).
4. Push (`git push origin feature/my-feature`).
5. Open a Pull Request.

Please respect the code of conduct and document your additions.

---

## 📄 License

This project is licensed under the **MIT License**. See the [LICENSE](https://github.com/Hichamjb/AI_Agnet_avance/blob/main/LICENSE) file for more information.

---

## 📬 Contact

**Hicham JB**
- GitHub: [@Hichamjb](https://github.com/Hichamjb)
- Project: [AI_Agnet_avance](https://github.com/Hichamjb/AI_Agnet_avance)

---

⭐ If this project helps you, don't hesitate to give it a star!
