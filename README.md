Voici un **README.md avancé et professionnel** pour ton projet renommé **AI_Agnet_avance**. Tu peux le copier directement dans ton dépôt GitHub.

```markdown
# 🤖 AI_Agnet_avance

> Agent IA avancé basé sur **LangGraph**, **MCP**, **RAG** et **mémoire long terme** pour la planification de voyage et l’assistance intelligente.

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-green)](https://langchain-ai.github.io/langgraph/)
[![MCP](https://img.shields.io/badge/MCP-Model%20Context%20Protocol-purple)](https://modelcontextprotocol.io/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Persistence-336791?logo=postgresql)](https://www.postgresql.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📌 À propos

**AI_Agnet_avance** (anciennement *Trip_Agnet_avance*) est un agent conversationnel intelligent conçu pour automatiser la planification de voyages et l’assistance à la décision.  
Il combine la puissance de **LangGraph** pour l’orchestration, un **LLM Gemini** pour le raisonnement, des **serveurs MCP** pour l’accès à des outils externes, un système de **mémoire long terme** et un module **RAG** pour interroger des documents personnalisés.

L’objectif est de fournir un assistant fiable, contextuel et évolutif, capable de gérer des demandes complexes tout en conservant l’historique et les préférences de l’utilisateur.

---

## ✨ Fonctionnalités clés

- 🧭 **Planification de voyage multi-étapes** : destinations, dates, transport, hébergement, activités, restaurants, budget.
- 🔌 **Découverte dynamique d’outils MCP** : recherche web, météo, récupération de contenu, mémoire, RAG.
- 🧠 **Mémoire long terme** : plus de 20 types de souvenirs (préférences, profil, objectifs, décisions, etc.).
- 📚 **RAG intégré** : ingestion de documents PDF, DOCX, TXT, MD, CSV et interrogation par similarité.
- 💾 **Persistance PostgreSQL** : historique des conversations via `AsyncPostgresSaver`.
- 🌍 **Multilingue** : l’agent répond dans la langue de l’utilisateur.
- 🛡️ **Fiabilité** : aucune information inventée, distinction entre données confirmées et estimations.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    U[Utilisateur] --> A[Agent LangGraph]
    A --> LLM[LLM Gemini]
    A --> MCP[Serveurs MCP]
    MCP --> T1[Tavily Search]
    MCP --> T2[Weather]
    MCP --> T3[Web Fetch]
    MCP --> T4[Memory & RAG]
    T4 --> PG[(PostgreSQL)]
    T4 --> CH[(ChromaDB)]
    A --> CP[PostgreSQL Checkpointer]
```

L’agent suit un workflow **LangGraph** de type :

```text
START → agent → tools_condition → tools → agent → END
```

Chaque nœud `agent` invoque le LLM avec les outils liés. Les outils MCP sont chargés dynamiquement au démarrage.

---

## 🧠 Mémoire long terme & RAG

Le serveur **Memory-RAG** expose trois outils principaux :

| Outil | Description |
|-------|-------------|
| `search_rag` | Recherche dans les documents uploadés (filtrage par `thread_id`) |
| `memory_search` | Recherche dans les souvenirs long terme (filtres par type) |
| `memory_save` | Sauvegarde d’informations durables sur l’utilisateur |

**Types de mémoire supportés** : `semantic`, `fact`, `episodic`, `event`, `preference`, `profile`, `procedural`, `skill`, `rule`, `entity`, `relationship`, `task`, `goal`, `plan`, `decision`, `working`, `conversation`, `summary`, `reflection`, `intuition`, `auto`.

Le module RAG découpe les documents en chunks de **900 caractères** avec un chevauchement de **150**, puis les indexe dans **ChromaDB** avec embeddings Google (`gemini-embedding-001`).

---

## 🔌 Serveurs MCP

| Serveur | Transport | Commande | Description |
|---------|-----------|----------|-------------|
| `tavily-mcp` | stdio | `npx -y tavily-mcp@latest` | Recherche web via Tavily (15 résultats max, images incluses) |
| `weather` | stdio | `mcp-server-weather` | Informations météo |
| `web_fetch` | stdio | `python -m mcp_server_fetch` | Récupération de contenu web |
| `Long_memory` | SSE | `http://127.0.0.1:8001/sse` | Mémoire long terme et RAG |

---

## 🛠️ Stack technique

- **Langage** : Python 3.11+
- **Orchestration** : LangGraph, LangChain
- **LLM** : Google Gemini (`gemini-3.5-flash-lite`)
- **MCP** : `langchain_mcp_adapters`
- **Base de données** : PostgreSQL asynchrone (`AsyncPostgresSaver`)
- **Vector store** : ChromaDB
- **Embeddings** : Google Gemini Embeddings
- **Recherche web** : Tavily
- **Météo** : MCP Weather Server

---

## 📁 Structure du projet

```text
AI_Agnet_avance/
├── backend/
│   ├── agent/                  # Cœur de l'agent (agent.py, state.py)
│   ├── app/                    # Application (API/interface à venir)
│   ├── config/                 # Configuration centralisée
│   ├── mcp_servers/            # Serveurs MCP (servers.py, memory_recherch_server.py)
│   ├── memory/                 # Mémoire long terme
│   ├── rag/                    # Système RAG
│   └── tools/                  # Outils
├── .env.example
├── requirements.txt
├── README.md
└── LICENSE
```

---

## ⚙️ Prérequis

- **Python** 3.11 ou supérieur
- **Node.js** (pour `npx tavily-mcp`)
- **PostgreSQL** (Render, Supabase, local, etc.)
- Clés API :
  - Google Gemini
  - Tavily
  - Weather
  - Google Maps (optionnel)

---

## 🚀 Installation

### 1. Cloner le dépôt

```bash
git clone https://github.com/Hichamjb/AI_Agnet_avance.git
cd AI_Agnet_avance/backend
```

### 2. Créer un environnement virtuel

```bash
python -m venv .venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Configurer les variables d’environnement

Copie le fichier `.env.example` vers `.env` puis renseigne les valeurs :

```bash
cp .env.example .env
```

### 5. Démarrer PostgreSQL

Assure-toi que la base de données est accessible et que `DATABASE_URL` est correctement configurée.

### 6. Lancer le serveur mémoire

```bash
python -m mcp_servers.memory_recherch_server
```

### 7. Lancer l’agent

```bash
python -m agent.agent
```

---

## 🔧 Configuration

| Variable | Description | Obligatoire |
|----------|-------------|-------------|
| `GROQ_API_KEY` | Clé API Groq | ✅ Oui |
| `GOOGLE_API_KEY` | Clé API Google Gemini | ✅ Oui |
| `TAVILY_API_KEY` | Clé API Tavily | Recommandé |
| `WEATHER_API_KEY` | Clé API météo | Recommandé |
| `GOOGLE_MAPS_API_KEY` | Clé API Google Maps | Optionnel |
| `DATABASE_URL` | URL PostgreSQL asynchrone | ✅ Oui |
| `MEMORY_SERVER_URL` | URL du serveur mémoire SSE | ✅ Oui |

Exemple de fichier `.env` :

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

## 💻 Utilisation

### Exemple Python

```python
import asyncio
from agent.agent import build_trip_agent

async def main():
    agent = await build_trip_agent()
    config = {"configurable": {"thread_id": "user-123"}}
    result = await agent.ainvoke(
        {"messages": [("user", "Planifie un voyage de 5 jours à Rome en octobre.")]},
        config=config,
    )
    print(result["messages"][-1].content)

if __name__ == "__main__":
    asyncio.run(main())
```

### Exemple de requête

```text
Je veux partir à Tokyo du 10 au 17 novembre 2025.
Budget : 2500 €. J’aime la culture, les temples et la cuisine locale.
Peux-tu me proposer un itinéraire complet avec hébergement et météo ?
```

L’agent va :
1. Rechercher les vols et hébergements via Tavily.
2. Consulter la météo.
3. Interroger la mémoire long terme pour les préférences.
4. Utiliser le RAG si des documents sont disponibles.
5. Générer une réponse structurée.

---

## 🧪 Tests

```bash
pytest
```

> Les tests seront ajoutés progressivement. La couverture cible est de 80 %.

---

## 🗺️ Roadmap

- [x] Backend agentique avec LangGraph
- [x] Intégration MCP (Tavily, Weather, Web Fetch)
- [x] Mémoire long terme et RAG
- [x] Persistance PostgreSQL
- [ ] API REST / FastAPI
- [ ] Interface web (React / Next.js)
- [ ] Authentification multi-utilisateurs
- [ ] Déploiement Docker & CI/CD
- [ ] Tests automatisés et documentation OpenAPI

---

## 🤝 Contribution

Les contributions sont les bienvenues !  
Pour proposer une amélioration :

1. Fork le projet
2. Crée une branche (`git checkout -b feature/ma-fonctionnalite`)
3. Commit tes changements (`git commit -m 'Ajout de ma fonctionnalité'`)
4. Push (`git push origin feature/ma-fonctionnalite`)
5. Ouvre une Pull Request

Merci de respecter le code de conduite et de documenter tes ajouts.

---

## 📄 Licence

Ce projet est sous licence **MIT**.  
Voir le fichier [LICENSE](LICENSE) pour plus d’informations.

---

## 📬 Contact

**Hicham JB**  
GitHub : [@Hichamjb](https://github.com/Hichamjb)  
Projet : [AI_Agnet_avance](https://github.com/Hichamjb/AI_Agnet_avance)

---

⭐ Si ce projet t’aide, n’hésite pas à lui donner une étoile !
```

Tu peux personnaliser les badges, les URLs et les commandes selon ton environnement réel. Si tu veux, je peux aussi te générer une version **anglaise** ou une version **plus courte** pour GitHub.
