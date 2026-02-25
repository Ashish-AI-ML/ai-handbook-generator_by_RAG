"""
AI Handbook Generator — Gradio Application

A chat interface for uploading PDFs, asking questions about their content,
and generating 20,000+ word handbooks using the AgentWrite pipeline.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import traceback
from pathlib import Path

import gradio as gr

import config
from pdf_processor import extract_text, get_text_stats
from rag_engine import RAGEngine
from handbook_generator import generate_handbook, GenerationProgress, count_words
import db

# ── Global state (per-session in a real app you'd use gr.State) ──
_current_doc_id: str | None = None
_current_doc_text: str | None = None
_current_rag: RAGEngine | None = None


# ═══════════════════════════════════════════════════════════════
#  PDF Upload Handler
# ═══════════════════════════════════════════════════════════════

async def handle_pdf_upload(file) -> str:
    """Process an uploaded PDF: extract text and index with LightRAG."""
    global _current_doc_id, _current_doc_text, _current_rag

    if file is None:
        return "⚠️ No file uploaded."

    try:
        # 1. Extract text (local — no network)
        print("[UPLOAD] Step 1: Extracting text from PDF...")
        pdf_path = file.name if hasattr(file, "name") else str(file)
        filename = Path(pdf_path).name
        text = extract_text(pdf_path)
        stats = get_text_stats(text)
        print(f"[UPLOAD] Step 1 OK: {stats['words']} words extracted")

        if stats["words"] < 100:
            return f"⚠️ Extracted only {stats['words']} words. The PDF might be image-based or empty."

        # 2. Save to DB
        print("[UPLOAD] Step 2: Saving to database...")
        try:
            doc_id = db.save_document(filename=filename, text_content=text)
        except Exception as e:
            print(f"[UPLOAD] Step 2 DB error (using fallback): {e}")
            doc_id = db.save_document(filename=filename, text_content="[stored locally]")
        _current_doc_id = doc_id
        _current_doc_text = text
        print(f"[UPLOAD] Step 2 OK: doc_id={doc_id}")

        # 3. Initialize LightRAG and index
        print("[UPLOAD] Step 3: Initializing RAG engine...")
        if _current_rag:
            await _current_rag.close()

        rag = RAGEngine(doc_id=doc_id)
        await rag.initialize()
        print("[UPLOAD] Step 3 OK: RAG engine initialized")

        print("[UPLOAD] Step 4: Indexing document (this may take a minute)...")
        await rag.index_document(text)
        _current_rag = rag
        print("[UPLOAD] Step 4 OK: Document indexed")

        # 5. Update status
        try:
            db.update_document_status(doc_id, "indexed")
        except Exception:
            pass  # Non-critical

        return (
            f"✅ **{filename}** processed successfully!\n\n"
            f"📊 **Stats:** {stats['words']:,} words, {stats['paragraphs']} paragraphs\n\n"
            f"🔗 Document indexed in knowledge graph. You can now:\n"
            f"- **Chat** about the document content\n"
            f"- **Generate** a comprehensive handbook"
        )

    except Exception as e:
        traceback.print_exc()
        return f"❌ Error processing PDF: {e}"


# ═══════════════════════════════════════════════════════════════
#  Chat Handler
# ═══════════════════════════════════════════════════════════════

async def handle_chat(message: str, history: list) -> str:
    """Handle a chat message: query the indexed document via LightRAG."""
    global _current_rag, _current_doc_id

    if not _current_rag:
        return "⚠️ Please upload a PDF first before chatting."

    if not message.strip():
        return "Please type a question."

    try:
        # Save user message
        if _current_doc_id:
            db.save_chat_message(_current_doc_id, "user", message)

        # Query LightRAG
        response = await _current_rag.query(message, mode="hybrid")

        # Save assistant response
        if _current_doc_id:
            db.save_chat_message(_current_doc_id, "assistant", response)

        return response

    except Exception as e:
        traceback.print_exc()
        return f"❌ Error: {e}"


# ═══════════════════════════════════════════════════════════════
#  Handbook Generation Handler
# ═══════════════════════════════════════════════════════════════

async def handle_generate_handbook(
    target_words: int,
    num_sections: int,
    progress=gr.Progress(track_tqdm=False),
) -> tuple[str, str | None]:
    """
    Generate a full handbook from the indexed document.
    Returns (status_message, handbook_markdown).
    """
    global _current_rag, _current_doc_text, _current_doc_id

    if not _current_rag or not _current_doc_text:
        return "⚠️ Please upload a PDF first.", None

    target_words = int(target_words)
    num_sections = int(num_sections)

    # Progress callback for the Gradio progress bar
    async def on_progress(p: GenerationProgress):
        pct = 0.0
        if p.phase == "planning":
            pct = 0.05
        elif p.phase == "writing" and p.total_sections > 0:
            pct = 0.05 + 0.90 * (p.current_section / p.total_sections)
        elif p.phase == "assembly":
            pct = 0.95
        progress(pct, desc=p.message)

    try:
        progress(0.0, desc="📋 Starting handbook generation...")

        handbook, plan = await generate_handbook(
            doc_text=_current_doc_text,
            rag=_current_rag,
            target_words=target_words,
            num_sections=num_sections,
            progress_callback=on_progress,
        )

        word_count = count_words(handbook)

        # Save to DB
        if _current_doc_id:
            db.save_handbook(
                document_id=_current_doc_id,
                title=plan.title,
                content=handbook,
                word_count=word_count,
            )

        status = (
            f"✅ **Handbook generated!**\n\n"
            f"📖 **Title:** {plan.title}\n"
            f"📊 **Word count:** {word_count:,} words\n"
            f"📑 **Sections:** {len(plan.sections)}\n\n"
            f"You can preview the handbook below and download it as a Markdown file."
        )

        return status, handbook

    except Exception as e:
        traceback.print_exc()
        return f"❌ Error generating handbook: {e}", None


def save_handbook_file(handbook_text: str | None) -> str | None:
    """Save handbook to a temp file for download."""
    if not handbook_text:
        return None
    tmp = tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".md",
        prefix="handbook_",
        delete=False,
        encoding="utf-8",
    )
    tmp.write(handbook_text)
    tmp.close()
    return tmp.name


# ═══════════════════════════════════════════════════════════════
#  Gradio UI
# ═══════════════════════════════════════════════════════════════

CUSTOM_CSS = """
.main-header {
    text-align: center;
    margin-bottom: 1rem;
}
.main-header h1 {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.2rem;
    font-weight: 800;
}
.main-header p {
    color: #6b7280;
    font-size: 1rem;
}
.status-box {
    padding: 1rem;
    border-radius: 8px;
    margin-top: 0.5rem;
}
"""


def build_app() -> gr.Blocks:
    with gr.Blocks(
        title="AI Handbook Generator",
        css=CUSTOM_CSS,
        theme=gr.themes.Soft(
            primary_hue="violet",
            secondary_hue="blue",
        ),
    ) as app:

        # ── Header ────────────────────────────────────────────
        gr.HTML("""
        <div class="main-header">
            <h1>📘 AI Handbook Generator</h1>
            <p>Upload a PDF → Chat about it → Generate a 20,000+ word handbook</p>
        </div>
        """)

        # Keep handbook text in state for download
        handbook_state = gr.State(value=None)

        with gr.Tabs() as tabs:

            # ═══════ Tab 1: Upload ════════════════════════════
            with gr.Tab("📄 Upload PDF", id="upload"):
                with gr.Row():
                    with gr.Column(scale=1):
                        pdf_input = gr.File(
                            label="Upload a PDF document",
                            file_types=[".pdf"],
                            type="filepath",
                        )
                        upload_btn = gr.Button(
                            "🚀 Process & Index",
                            variant="primary",
                            size="lg",
                        )
                    with gr.Column(scale=1):
                        upload_status = gr.Markdown(
                            value="*Upload a PDF to get started...*",
                            label="Status",
                        )

                upload_btn.click(
                    fn=handle_pdf_upload,
                    inputs=[pdf_input],
                    outputs=[upload_status],
                )

            # ═══════ Tab 2: Chat ══════════════════════════════
            with gr.Tab("💬 Chat", id="chat"):
                chatbot = gr.Chatbot(
                    label="Chat with your document",
                    height=500,
                )
                chat_input = gr.Textbox(
                    label="Your question",
                    placeholder="Ask anything about the uploaded document...",
                    lines=2,
                )
                chat_btn = gr.Button("Send", variant="primary")

                async def chat_wrapper(message, history):
                    if not message.strip():
                        return history, ""
                    history = history or []
                    response = await handle_chat(message, history)
                    history.append({"role": "user", "content": message})
                    history.append({"role": "assistant", "content": response})
                    return history, ""

                chat_btn.click(
                    fn=chat_wrapper,
                    inputs=[chat_input, chatbot],
                    outputs=[chatbot, chat_input],
                )
                chat_input.submit(
                    fn=chat_wrapper,
                    inputs=[chat_input, chatbot],
                    outputs=[chatbot, chat_input],
                )

            # ═══════ Tab 3: Generate Handbook ═════════════════
            with gr.Tab("📘 Generate Handbook", id="handbook"):
                with gr.Row():
                    with gr.Column(scale=1):
                        target_words_input = gr.Slider(
                            minimum=5000,
                            maximum=40000,
                            value=config.HANDBOOK_TARGET_WORDS,
                            step=1000,
                            label="Target Word Count",
                        )
                        num_sections_input = gr.Slider(
                            minimum=5,
                            maximum=50,
                            value=config.HANDBOOK_SECTIONS,
                            step=1,
                            label="Number of Sections",
                        )
                        generate_btn = gr.Button(
                            "📖 Generate Handbook",
                            variant="primary",
                            size="lg",
                        )
                        gen_status = gr.Markdown(
                            value="*Configure options and click Generate...*",
                            label="Status",
                        )
                        download_btn = gr.Button(
                            "⬇️ Download Handbook (.md)",
                            variant="secondary",
                            interactive=False,
                        )
                        download_file = gr.File(
                            label="Download",
                            visible=False,
                        )

                    with gr.Column(scale=2):
                        handbook_preview = gr.Markdown(
                            value="*Your generated handbook will appear here...*",
                            label="Handbook Preview",
                        )

                async def generate_wrapper(target_words, num_sections, progress=gr.Progress()):
                    status, handbook = await handle_generate_handbook(
                        target_words, num_sections, progress
                    )
                    return (
                        status,
                        handbook or "*Generation failed. See status for details.*",
                        handbook,
                        gr.update(interactive=handbook is not None),
                    )

                generate_btn.click(
                    fn=generate_wrapper,
                    inputs=[target_words_input, num_sections_input],
                    outputs=[gen_status, handbook_preview, handbook_state, download_btn],
                )

                def handle_download(handbook_text):
                    if not handbook_text:
                        return gr.update(visible=False)
                    filepath = save_handbook_file(handbook_text)
                    return gr.update(value=filepath, visible=True)

                download_btn.click(
                    fn=handle_download,
                    inputs=[handbook_state],
                    outputs=[download_file],
                )

    return app


# ═══════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    config.print_config_status()
    issues = config.validate()
    critical = [i for i in issues if "XAI_API_KEY" in i or "EMBEDDING" in i]
    if critical:
        print("\n❌ Cannot start: missing critical API keys.")
        for c in critical:
            print(f"   → {c}")
        print("\nCopy .env.example to .env and fill in your keys.")
        exit(1)

    app = build_app()
    app.launch(
        server_name=config.APP_HOST,
        server_port=config.APP_PORT,
        share=False,
    )
