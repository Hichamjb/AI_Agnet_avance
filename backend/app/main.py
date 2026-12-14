import os
import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from config import config

# Intégration optionnelle du SDK officiel Google GenAI (si installé et configuré)
try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

app = FastAPI(
    title="AI Agent Avancé - Backend API",
    description="API FastAPI pour l'interface interactive de Hichamjb/AI_Agnet_avance",
    version="1.0.0",
)

# Configuration CORS indispensable pour autoriser les requêtes depuis l'interface HTML locale
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En production, restreindre aux domaines autorisés
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# MODÈLES DE DONNÉES (PYDANTIC)
# ==========================================

class MessageHistory(BaseModel):
    role: str
    content: str


class AgentRequest(BaseModel):
    prompt: str = Field(..., description="Instruction ou question envoyée à l'agent")
    session_id: Optional[str] = Field(default_factory=lambda: str(uuid.uuid4()))
    persona: Optional[str] = Field(default="Assistant Avancé", description="Rôle système actif")
    tools: Optional[List[str]] = Field(default_factory=list, description="Liste des outils activés")
    file_context: Optional[str] = Field(default=None, description="Contenu d'un fichier importé")
    history: Optional[List[MessageHistory]] = Field(default_factory=list)
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=2.0)


class ThoughtStep(BaseModel):
    step: str
    detail: str


class AgentResponse(BaseModel):
    session_id: str
    response: str
    thought_process: List[ThoughtStep]
    tools_used: List[str]
    metrics: Dict[str, Any]


# ==========================================
# LOGIQUE DE L'AGENT & OUTILS
# ==========================================

PERSONA_PROMPTS = {
    "Assistant Avancé": "Tu es un agent IA expert, précis, structuré et pédagogue.",
    "Architecte Logiciel": "Tu es un architecte logiciel senior spécialisé en Python, APIs et systèmes distribués.",
    "Analyste Data": "Tu es un data scientist rigoureux qui analyse les données, détecte les anomalies et synthétise les résultats.",
}


def execute_agent_tools(prompt: str, enabled_tools: List[str]) -> tuple[List[ThoughtStep], List[str], str]:
    """
    Simule ou exécute les outils locaux de votre dépôt AI_Agnet_avance.
    Branchez ici vos propres fonctions Python (recherche web, exécution de code, RAG, etc.).
    """
    thoughts: List[ThoughtStep] = [
        ThoughtStep(
            step="Analyse de l'intention",
            detail=f"Analyse du prompt ({len(prompt)} caractères) avec {len(enabled_tools)} outil(s) actif(s)."
        )
    ]
    used_tools: List[str] = []
    tool_context = ""

    if "web_search" in enabled_tools:
        used_tools.append("web_search")
        thoughts.append(ThoughtStep(
            step="Outil : Recherche Web",
            detail="Vérification des sources externes pertinentes effectuée."
        ))
        tool_context += "\n[Résultat Recherche Web] : Données contextuelles récupérées avec succès."

    if "code_interpreter" in enabled_tools:
        used_tools.append("code_interpreter")
        thoughts.append(ThoughtStep(
            step="Outil : Exécuteur Python",
            detail="Environnement sandbox prêt pour l'évaluation logique/mathématique."
        ))

    if "rag_memory" in enabled_tools:
        used_tools.append("rag_memory")
        thoughts.append(ThoughtStep(
            step="Outil : Mémoire Vectorielle",
            detail="Interrogation de la base de connaissances locale terminée."
        ))

    return thoughts, used_tools, tool_context


async def run_llm_inference(request: AgentRequest, tool_context: str) -> str:
    """
    Appelle le modèle LLM si GEMINI_API_KEY est définie, sinon renvoie une réponse
    structurée depuis le moteur local Python.
    """
    system_instruction = PERSONA_PROMPTS.get(request.persona, request.persona)
    full_prompt = request.prompt

    if request.file_context:
        full_prompt += f"\n\n--- Contexte du fichier joint ---\n{request.file_context}"
    if tool_context:
        full_prompt += f"\n\n--- Contexte des outils ---\n{tool_context}"

    api_key = os.getenv("GEMINI_API_KEY")

    if GENAI_AVAILABLE and api_key:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=full_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=request.temperature,
            ),
        )
        return response.text

    # Fallback local si aucune clé API n'est configurée (idéal pour tester l'architecture)
    return (
        f"### Réponse du Backend FastAPI (`{request.persona}`)\n\n"
        f"Votre requête a bien été traitée par le serveur local Python :\n"
        f"> **{request.prompt}**\n\n"
        f"- **Outils actifs** : {', '.join(request.tools) if request.tools else 'Aucun'}\n"
        f"- **Fichier joint** : {'Oui' if request.file_context else 'Non'}\n\n"
        f"*Astuce : définissez la variable d'environnement `GEMINI_API_KEY` ou branchez votre propre pipeline dans `run_llm_inference()` pour activer la génération IA complète.*"
    )


# ==========================================
# ROUTES API
# ==========================================

@app.get("/")
async def root():
    return {"status": "online", "service": "AI Agent Avancé Backend"}


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "genai_sdk_installed": GENAI_AVAILABLE,
        "api_key_configured": bool(os.getenv("GEMINI_API_KEY")),
    }


@app.post("/api/chat", response_model=AgentResponse)
@app.post("/chat", response_model=AgentResponse)
async def chat_endpoint(request: AgentRequest):
    start_time = time.perf_counter()

    if not request.prompt.strip():
        raise HTTPException(status_code=400, detail="Le champ 'prompt' ne peut pas être vide.")

    try:
        # 1. Exécution des outils et construction du Chain-of-Thought
        thoughts, used_tools, tool_context = execute_agent_tools(
            request.prompt, request.tools or []
        )

        # 2. Génération de la réponse
        thoughts.append(ThoughtStep(
            step="Synthèse & Génération",
            detail=f"Rédaction de la réponse finale sous le persona '{request.persona}'."
        ))
        final_answer = await run_llm_inference(request, tool_context)

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return AgentResponse(
            session_id=request.session_id,
            response=final_answer,
            thought_process=thoughts,
            tools_used=used_tools,
            metrics={
                "latency_ms": elapsed_ms,
                "persona": request.persona,
                "estimated_tokens": len(final_answer.split()) * 2,
            },
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur interne de l'agent : {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)