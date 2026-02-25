"""Supabase helper — stores document metadata, chat history, and handbooks.

If Supabase credentials are not configured the module silently falls back
to in-memory dicts so the rest of the app still works for local development.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import config

# ── Lazy Supabase client ──────────────────────────────────────
_client = None


def _get_client():
    global _client
    if _client is not None:
        return _client
    if not config.SUPABASE_URL or not config.SUPABASE_KEY:
        return None
    from supabase import create_client
    _client = create_client(config.SUPABASE_URL, config.SUPABASE_KEY)
    return _client


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── In-memory fallback store ──────────────────────────────────
_mem: dict[str, list[dict]] = {"documents": [], "chat_history": [], "handbooks": []}


# ═══════════════════════════════════════════════════════════════
#  Documents
# ═══════════════════════════════════════════════════════════════

def save_document(filename: str, text_content: str, status: str = "processing") -> str:
    """Save document metadata. Returns the document id."""
    doc_id = str(uuid.uuid4())
    row = {
        "id": doc_id,
        "filename": filename,
        "text_content": text_content[:50_000],  # truncate for DB (full text in LightRAG)
        "status": status,
        "created_at": _now_iso(),
    }
    client = _get_client()
    if client:
        client.table("documents").insert(row).execute()
    else:
        _mem["documents"].append(row)
    return doc_id


def update_document_status(doc_id: str, status: str) -> None:
    client = _get_client()
    if client:
        client.table("documents").update({"status": status}).eq("id", doc_id).execute()
    else:
        for d in _mem["documents"]:
            if d["id"] == doc_id:
                d["status"] = status


def get_document(doc_id: str) -> dict | None:
    client = _get_client()
    if client:
        resp = client.table("documents").select("*").eq("id", doc_id).execute()
        return resp.data[0] if resp.data else None
    for d in _mem["documents"]:
        if d["id"] == doc_id:
            return d
    return None


# ═══════════════════════════════════════════════════════════════
#  Chat history
# ═══════════════════════════════════════════════════════════════

def save_chat_message(document_id: str, role: str, message: str) -> str:
    msg_id = str(uuid.uuid4())
    row = {
        "id": msg_id,
        "document_id": document_id,
        "role": role,
        "message": message,
        "created_at": _now_iso(),
    }
    client = _get_client()
    if client:
        client.table("chat_history").insert(row).execute()
    else:
        _mem["chat_history"].append(row)
    return msg_id


def get_chat_history(document_id: str) -> list[dict]:
    client = _get_client()
    if client:
        resp = (
            client.table("chat_history")
            .select("*")
            .eq("document_id", document_id)
            .order("created_at")
            .execute()
        )
        return resp.data
    return [m for m in _mem["chat_history"] if m["document_id"] == document_id]


# ═══════════════════════════════════════════════════════════════
#  Handbooks
# ═══════════════════════════════════════════════════════════════

def save_handbook(document_id: str, title: str, content: str, word_count: int) -> str:
    hb_id = str(uuid.uuid4())
    row = {
        "id": hb_id,
        "document_id": document_id,
        "title": title,
        "content": content,
        "word_count": word_count,
        "created_at": _now_iso(),
    }
    client = _get_client()
    if client:
        client.table("handbooks").insert(row).execute()
    else:
        _mem["handbooks"].append(row)
    return hb_id


def get_handbook(handbook_id: str) -> dict | None:
    client = _get_client()
    if client:
        resp = client.table("handbooks").select("*").eq("id", handbook_id).execute()
        return resp.data[0] if resp.data else None
    for h in _mem["handbooks"]:
        if h["id"] == handbook_id:
            return h
    return None


def list_handbooks(document_id: str) -> list[dict]:
    client = _get_client()
    if client:
        resp = (
            client.table("handbooks")
            .select("id, title, word_count, created_at")
            .eq("document_id", document_id)
            .order("created_at", desc=True)
            .execute()
        )
        return resp.data
    return [
        {k: h[k] for k in ("id", "title", "word_count", "created_at")}
        for h in _mem["handbooks"]
        if h["document_id"] == document_id
    ]
