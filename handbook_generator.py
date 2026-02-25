"""
Handbook Generator — AgentWrite / LongWriter pipeline.

Generates 20,000+ word structured handbooks by:
  1. Planning: Creating a detailed outline with section topics and word targets
  2. Writing: Generating each section sequentially with RAG context
  3. Assembly: Concatenating sections into a formatted Markdown document
"""

from __future__ import annotations

import json
import re
import asyncio
from dataclasses import dataclass, field
from typing import AsyncIterator

from openai import AsyncOpenAI

import config
from rag_engine import RAGEngine


# ── Data classes ──────────────────────────────────────────────

@dataclass
class SectionPlan:
    """A single section in the handbook outline."""
    number: int
    heading: str
    main_point: str
    word_count: int


@dataclass
class HandbookPlan:
    """Full outline for the handbook."""
    title: str
    sections: list[SectionPlan] = field(default_factory=list)
    total_target_words: int = 0


@dataclass
class GenerationProgress:
    """Tracks generation progress for the UI."""
    phase: str  # "planning" | "writing" | "assembly"
    current_section: int = 0
    total_sections: int = 0
    words_written: int = 0
    target_words: int = 0
    message: str = ""


# ── OpenAI client ─────────────────────────────────────────────

def _get_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=config.OPENAI_API_KEY,
        base_url=config.LLM_BASE_URL,
    )


async def _llm_call(
    prompt: str,
    system_prompt: str = "",
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> str:
    """Make a single LLM call to OpenAI."""
    client = _get_client()
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    resp = await client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


# ═══════════════════════════════════════════════════════════════
#  Phase 1: Planning
# ═══════════════════════════════════════════════════════════════

PLAN_SYSTEM_PROMPT = """\
You are an expert technical writer and instructional designer. Your task is to
create a detailed outline for a comprehensive handbook.

You MUST respond with ONLY valid JSON — no markdown fencing, no commentary.
The JSON object must have this exact schema:
{{
  "title": "Handbook title",
  "sections": [
    {{
      "number": 1,
      "heading": "Section Heading",
      "main_point": "One-sentence summary of what this section covers",
      "word_count": 800
    }}
  ]
}}

Rules:
- Create EXACTLY {num_sections} sections
- The total word_count across all sections must equal approximately {target_words}
- Each section should have between 500 and 1200 words
- Include an Introduction as section 1 and a Conclusion as the final section
- Sections should flow logically and build upon each other
- The handbook should be comprehensive, covering all major aspects of the source material
"""

PLAN_USER_PROMPT = """\
Create a detailed handbook outline based on the following source document content.

SOURCE DOCUMENT SUMMARY (first ~4000 chars):
\"\"\"
{doc_summary}
\"\"\"

The handbook should comprehensively cover all the key topics, concepts, methods,
and practical insights from this document. Target total length: {target_words} words
across {num_sections} sections.

Respond with ONLY the JSON outline.
"""


async def generate_plan(
    doc_text: str,
    target_words: int | None = None,
    num_sections: int | None = None,
) -> HandbookPlan:
    """
    Phase 1: Generate a structured outline for the handbook.
    """
    target_words = target_words or config.HANDBOOK_TARGET_WORDS
    num_sections = num_sections or config.HANDBOOK_SECTIONS

    # Use first ~4000 chars as summary for planning (the RAG will provide
    # detailed context during the writing phase)
    doc_summary = doc_text[:4000]

    system = PLAN_SYSTEM_PROMPT.format(
        num_sections=num_sections,
        target_words=target_words,
    )
    user = PLAN_USER_PROMPT.format(
        doc_summary=doc_summary,
        target_words=target_words,
        num_sections=num_sections,
    )

    raw = await _llm_call(system_prompt=system, prompt=user, temperature=0.5, max_tokens=4096)

    # Robust JSON extraction — handles markdown fences, extra text, etc.
    raw = raw.strip()

    # Strategy 1: Strip markdown code fences
    if "```" in raw:
        # Remove ```json ... ``` or ``` ... ```
        fenced = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", raw, re.DOTALL)
        if fenced:
            raw = fenced.group(1).strip()

    # Strategy 2: Try direct parse
    data = None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Strategy 3: Extract JSON object from surrounding text
    if data is None:
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group())
            except json.JSONDecodeError:
                pass

    if data is None:
        raise ValueError(f"Could not parse plan JSON from LLM response. Raw response:\n{raw[:500]}")

    plan = HandbookPlan(
        title=data["title"],
        total_target_words=target_words,
        sections=[
            SectionPlan(
                number=s["number"],
                heading=s["heading"],
                main_point=s["main_point"],
                word_count=s.get("word_count", target_words // num_sections),
            )
            for s in data["sections"]
        ],
    )
    return plan


# ═══════════════════════════════════════════════════════════════
#  Phase 2: Sequential Section Writing
# ═══════════════════════════════════════════════════════════════

WRITE_SYSTEM_PROMPT = """\
You are an expert technical writer producing a section of a comprehensive handbook.

WRITING GUIDELINES:
- Write in a clear, authoritative, and educational tone
- Use subheadings (### level) within the section to organize content
- Include concrete examples, explanations, and practical insights
- Reference specific information from the provided context
- Aim for EXACTLY {word_count} words — this is critical
- Do NOT include the section heading itself (it will be added automatically)
- Write dense, information-rich paragraphs — avoid filler
- Use bullet points and numbered lists where appropriate
- Ensure smooth transitions between paragraphs
"""

WRITE_USER_PROMPT = """\
Write section {section_number} of the handbook "{handbook_title}".

SECTION HEADING: {heading}
SECTION FOCUS: {main_point}
TARGET LENGTH: {word_count} words

OVERALL HANDBOOK OUTLINE (for context and coherence):
{outline_summary}

RELEVANT CONTEXT FROM SOURCE DOCUMENT:
\"\"\"
{rag_context}
\"\"\"

{previous_sections_context}

Now write this section. Target EXACTLY {word_count} words. Write rich, detailed,
informative content grounded in the source material above.
"""


def _outline_summary(plan: HandbookPlan) -> str:
    """Format the outline as a readable summary."""
    lines = [f"# {plan.title}\n"]
    for s in plan.sections:
        lines.append(f"  {s.number}. {s.heading} — {s.main_point} (~{s.word_count} words)")
    return "\n".join(lines)


async def write_section(
    plan: HandbookPlan,
    section: SectionPlan,
    rag_context: str,
    previous_summaries: list[str],
) -> str:
    """
    Phase 2 (per-section): Write one section of the handbook.
    """
    # Build context about previous sections for continuity
    prev_ctx = ""
    if previous_summaries:
        prev_ctx = "PREVIOUSLY WRITTEN SECTIONS (summaries for continuity):\n"
        for ps in previous_summaries[-3:]:  # Last 3 summaries to save tokens
            prev_ctx += f"- {ps}\n"

    system = WRITE_SYSTEM_PROMPT.format(word_count=section.word_count)
    user = WRITE_USER_PROMPT.format(
        section_number=section.number,
        handbook_title=plan.title,
        heading=section.heading,
        main_point=section.main_point,
        word_count=section.word_count,
        outline_summary=_outline_summary(plan),
        rag_context=rag_context[:6000],  # Cap context to manage tokens
        previous_sections_context=prev_ctx,
    )

    content = await _llm_call(
        system_prompt=system,
        prompt=user,
        temperature=0.7,
        max_tokens=max(2048, section.word_count * 2),  # generous token budget
    )
    return content.strip()


def _summarize_section(heading: str, content: str, max_words: int = 60) -> str:
    """Create a brief summary of a written section for continuity context."""
    words = content.split()[:max_words]
    return f"[{heading}]: {' '.join(words)}..."


# ═══════════════════════════════════════════════════════════════
#  Phase 3: Assembly
# ═══════════════════════════════════════════════════════════════

def assemble_handbook(plan: HandbookPlan, sections_content: list[str]) -> str:
    """
    Combine all written sections into a formatted Markdown handbook.
    """
    parts: list[str] = []

    # Title
    parts.append(f"# {plan.title}\n")

    # Table of Contents
    parts.append("## Table of Contents\n")
    for s in plan.sections:
        anchor = s.heading.lower().replace(" ", "-").replace(":", "")
        anchor = re.sub(r"[^a-z0-9\-]", "", anchor)
        parts.append(f"{s.number}. [{s.heading}](#{anchor})")
    parts.append("\n---\n")

    # Sections
    for section, content in zip(plan.sections, sections_content):
        parts.append(f"## {section.number}. {section.heading}\n")
        parts.append(content)
        parts.append("\n---\n")

    handbook = "\n".join(parts)
    return handbook


def count_words(text: str) -> int:
    """Count words in text."""
    return len(text.split())


# ═══════════════════════════════════════════════════════════════
#  Full Pipeline
# ═══════════════════════════════════════════════════════════════

async def generate_handbook(
    doc_text: str,
    rag: RAGEngine,
    target_words: int | None = None,
    num_sections: int | None = None,
    progress_callback=None,
) -> tuple[str, HandbookPlan]:
    """
    Full AgentWrite pipeline: Plan → Write → Assemble.

    Args:
        doc_text: The full text of the source document.
        rag: An initialised RAGEngine with the document already indexed.
        target_words: Target total word count.
        num_sections: Number of sections to generate.
        progress_callback: Optional async callable(GenerationProgress) for UI updates.

    Returns:
        Tuple of (handbook_markdown, plan).
    """
    target_words = target_words or config.HANDBOOK_TARGET_WORDS
    num_sections = num_sections or config.HANDBOOK_SECTIONS

    async def _notify(progress: GenerationProgress):
        if progress_callback:
            await progress_callback(progress)

    # ── Phase 1: Planning ─────────────────────────────────────
    await _notify(GenerationProgress(
        phase="planning",
        message="📋 Generating handbook outline...",
        target_words=target_words,
    ))

    plan = await generate_plan(doc_text, target_words, num_sections)

    await _notify(GenerationProgress(
        phase="planning",
        total_sections=len(plan.sections),
        message=f"📋 Outline ready: {plan.title} ({len(plan.sections)} sections)",
        target_words=target_words,
    ))

    # ── Phase 2: Sequential Writing ───────────────────────────
    sections_content: list[str] = []
    previous_summaries: list[str] = []
    total_words = 0

    for section in plan.sections:
        await _notify(GenerationProgress(
            phase="writing",
            current_section=section.number,
            total_sections=len(plan.sections),
            words_written=total_words,
            target_words=target_words,
            message=f"✍️ Writing section {section.number}/{len(plan.sections)}: {section.heading}",
        ))

        # Retrieve relevant context from RAG
        rag_context = await rag.query_for_section(section.heading + " — " + section.main_point)

        # Write the section
        content = await write_section(plan, section, rag_context, previous_summaries)
        sections_content.append(content)

        # Track progress
        section_words = count_words(content)
        total_words += section_words
        previous_summaries.append(_summarize_section(section.heading, content))

    # ── Phase 3: Assembly ─────────────────────────────────────
    await _notify(GenerationProgress(
        phase="assembly",
        current_section=len(plan.sections),
        total_sections=len(plan.sections),
        words_written=total_words,
        target_words=target_words,
        message=f"📖 Assembling handbook... ({total_words:,} words written)",
    ))

    handbook = assemble_handbook(plan, sections_content)
    final_words = count_words(handbook)

    await _notify(GenerationProgress(
        phase="assembly",
        current_section=len(plan.sections),
        total_sections=len(plan.sections),
        words_written=final_words,
        target_words=target_words,
        message=f"✅ Handbook complete! {final_words:,} words",
    ))

    return handbook, plan
