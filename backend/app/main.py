import asyncio
import shutil
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

# Racine du projet : Trip_Agnet_avance/
BASE_DIR = Path(__file__).resolve().parents[2]
DOCUMENTS_DIR = BASE_DIR / "documents"
TEMPLATES_DIR = BASE_DIR / "templates"
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Hicham Trip — AI Travel & RAG API",
    description="Backend FastAPI pour Hicham Trip (Planification, Booking & RAG Documents)",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Instance unique de l'agent + historiques en mémoire par thread_id
agent = None
_agent_lock = asyncio.Lock()
histories: Dict[str, List[Any]] = {}


# ==========================================
# MODÈLES PYDANTIC
# ==========================================

class ChatRequest(BaseModel):
    user_input: str = Field(..., min_length=1, description="Question ou demande de voyage")
    thread_id: Optional[str] = Field(default=None, description="Identifiant de session")
    user_id: Optional[str] = Field(default="hicham", description="Identifiant utilisateur (frontend)")


class ChatResponse(BaseModel):
    thread_id: str
    answer: str
    flight_results: Any = ""
    hotel_results: Any = ""
    itinerary: Any = ""
    llm_calls: int = 0
    latency_ms: int = 0


class DocumentInfo(BaseModel):
    filename: str
    size_bytes: int
    download_url: str


class DocumentUploadResponse(BaseModel):
    status: str
    thread_id: str
    filename: str
    size_bytes: int
    chunks: int
    download_url: str


# ==========================================
# UTILITAIRES
# ==========================================

async def get_agent():
    """Initialise l'agent LangGraph une seule fois via await build_trip_agent()."""
    global agent
    if agent is None:
        async with _agent_lock:
            if agent is None:
                from backend.agent.agent import build_trip_agent
                agent = await build_trip_agent()
    return agent


def extract_answer(content: Any) -> str:
    """Extrait proprement le texte (compatible str et blocs Gemini/Claude)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(content)


def _get_safe_thread_dir(thread_id: str) -> Path:
    safe_thread = Path(thread_id).name
    target = (DOCUMENTS_DIR / safe_thread).resolve()
    if not str(target).startswith(str(DOCUMENTS_DIR.resolve())):
        raise HTTPException(status_code=400, detail="Identifiant de thread invalide.")
    return target


def _list_thread_filenames(thread_id: str) -> List[str]:
    folder = _get_safe_thread_dir(thread_id)
    if not folder.exists():
        return []
    return sorted([p.name for p in folder.iterdir() if p.is_file()])


# ==========================================
# ROUTES INTERFACE & SANTÉ
# ==========================================

@app.get("/")
async def serve_frontend():
    html_file = TEMPLATES_DIR / "intex.html"
    if not html_file.exists():
        raise HTTPException(status_code=404, detail=f"Fichier introuvable : {html_file}")
    return FileResponse(html_file)


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)


@app.get("/health")
async def health_check() -> Dict[str, str]:
    return {"status": "ok", "service": "Hicham Trip API"}


# ==========================================
# ROUTE CHAT (VOYAGE, BOOKING & QUESTIONS SUR FICHIERS)
# ==========================================

@app.post("/api/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    start_time = time.perf_counter()
    thread_id = payload.thread_id or f"thread_{uuid.uuid4().hex}"
    user_id = payload.user_id or "hicham"

    config_user = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": user_id,
        }
    }

    try:
        trip_agent = await get_agent()

        # Injection automatique du contexte des fichiers indexés dans le RAG pour ce thread
        attached_files = _list_thread_filenames(thread_id)
        agent_prompt = payload.user_input
        if attached_files:
            files_list = ", ".join(attached_files)
            agent_prompt = (
                f"{payload.user_input}\n\n"
                f"[Contexte Documents RAG — thread_id='{thread_id}' | "
                f"Fichiers disponibles : {files_list}. "
                f"Si la demande porte sur un fichier ou son contenu, utilise l'outil de recherche RAG avec thread_id='{thread_id}'.]"
            )

        history = [*histories.get(thread_id, []), HumanMessage(content=agent_prompt)]

        response = await trip_agent.ainvoke(
            {"messages": history},
            config=config_user,
        )

        histories[thread_id] = response["messages"]
        latest_message = response["messages"][-1]
        answer = extract_answer(latest_message.content)

        return ChatResponse(
            thread_id=thread_id,
            answer=answer,
            flight_results=response.get("flight_results", ""),
            hotel_results=response.get("hotel_results", ""),
            itinerary=response.get("itinerary", ""),
            llm_calls=response.get("llm_calls", 0),
            latency_ms=int((time.perf_counter() - start_time) * 1000),
        )
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Erreur agent : {str(exc)}")


# ==========================================
# ROUTES FICHIERS (UPLOAD, LISTE & DOWNLOAD)
# ==========================================

@app.post("/api/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    thread_id: Optional[str] = Form(default=None),
) -> DocumentUploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Aucun fichier fourni.")

    active_thread_id = thread_id or f"thread_{uuid.uuid4().hex}"
    safe_filename = Path(file.filename).name
    thread_folder = _get_safe_thread_dir(active_thread_id)
    thread_folder.mkdir(parents=True, exist_ok=True)
    destination_path = thread_folder / safe_filename

    try:
        with destination_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        from backend.rag.rag import add_document_to_rag

        rag_result = await run_in_threadpool(
            add_document_to_rag,
            str(destination_path),
            active_thread_id,
        )

        indexed_name = rag_result.get("filename", safe_filename)
        download_url = f"/api/documents/{quote(active_thread_id)}/{quote(safe_filename)}"

        return DocumentUploadResponse(
            status="indexed",
            thread_id=active_thread_id,
            filename=indexed_name,
            size_bytes=destination_path.stat().st_size,
            chunks=rag_result.get("chunks", 0),
            download_url=download_url,
        )
    except ValueError as val_err:
        if destination_path.exists():
            destination_path.unlink()
        raise HTTPException(status_code=400, detail=str(val_err))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Erreur indexation : {str(exc)}")
    finally:
        await file.close()


@app.get("/api/documents/{thread_id}", response_model=List[DocumentInfo])
async def list_documents(thread_id: str) -> List[DocumentInfo]:
    folder = _get_safe_thread_dir(thread_id)
    if not folder.exists():
        return []

    docs: List[DocumentInfo] = []
    for file_path in sorted(folder.iterdir()):
        if file_path.is_file():
            docs.append(
                DocumentInfo(
                    filename=file_path.name,
                    size_bytes=file_path.stat().st_size,
                    download_url=f"/api/documents/{quote(Path(thread_id).name)}/{quote(file_path.name)}",
                )
            )
    return docs


@app.get("/api/documents/{thread_id}/{filename}")
async def download_document(thread_id: str, filename: str):
    """Permet de télécharger n'importe quel fichier ajouté dans documents/<thread_id>/."""
    folder = _get_safe_thread_dir(thread_id)
    safe_name = Path(filename).name
    file_path = (folder / safe_name).resolve()

    if not str(file_path).startswith(str(folder)) or not file_path.exists():
        raise HTTPException(status_code=404, detail="Fichier introuvable.")

    return FileResponse(
        path=file_path,
        filename=safe_name,
        media_type="application/octet-stream",
    )