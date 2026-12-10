"""Local Ollama LLM client for evidence-based gap reasoning and executive summaries."""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

import requests

from config import (
    ALL_SEVERITIES,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    SEVERITY_HIGH,
    SEVERITY_INFO,
    SEVERITY_LOW,
    SEVERITY_MEDIUM,
    STATUS_ADDITIONAL,
    STATUS_CONFLICTING,
    STATUS_COVERED,
    STATUS_MISSING,
    STATUS_PARTIAL,
)
from src.models import DocumentChunk, EvidenceMatch, GapFinding

VALID_CLIENT_STATUSES = {
    STATUS_COVERED,
    STATUS_PARTIAL,
    STATUS_MISSING,
    STATUS_CONFLICTING,
}


class OllamaError(Exception):
    """Raised when the local Ollama service or model request fails."""


def check_ollama_health(base_url: str = DEFAULT_OLLAMA_URL, timeout: int = 5) -> Tuple[bool, List[str], str]:
    """Check if local Ollama is reachable and list installed model names."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        models = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
        if not models:
            return True, [], "Ollama is running, but no models are installed yet."
        return True, models, f"Connected ({len(models)} model(s) available)."
    except requests.ConnectionError:
        return False, [], f"Cannot connect to Ollama at {base_url}. Ensure Ollama is running."
    except requests.Timeout:
        return False, [], f"Timed out connecting to Ollama at {base_url}."
    except Exception as exc:
        return False, [], f"Ollama health check failed: {exc}"


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse JSON from LLM output, stripping markdown fences if present."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    # Attempt substring extraction for first balanced JSON object
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(cleaned[start : end + 1])
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

    raise OllamaError(f"Ollama returned non-JSON response: {raw_text[:250]}")


class OllamaClient:
    """Thin, reliable wrapper around Ollama's local /api/chat endpoint."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_OLLAMA_MODEL,
        timeout_seconds: int = 180,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.session = requests.Session()

    def _chat(
        self,
        system_prompt: str,
        user_prompt: str,
        expect_json: bool = True,
    ) -> str:
        url = f"{self.base_url}/api/chat"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.1,
                "num_ctx": 2048,
                "num_predict": 400,
            },
        }
        if expect_json:
            payload["format"] = "json"

        try:
            resp = self.session.post(url, json=payload, timeout=self.timeout_seconds)
            resp.raise_for_status()
            body = resp.json()
            content = body.get("message", {}).get("content", "")
            if not content:
                raise OllamaError("Ollama returned an empty response.")
            return content
        except requests.RequestException as exc:
            raise OllamaError(f"Ollama request error ({self.model}): {exc}") from exc

    def evaluate_requirement(
        self,
        client_chunk: DocumentChunk,
        evidence: List[EvidenceMatch],
        deterministic_cues: List[str],
    ) -> Dict[str, Any]:
        """Evaluate a client requirement against retrieved company evidence."""
        evidence_block = "\n".join(
            f"- [Evidence #{idx + 1} | Source: {m.doc_name} | {m.location_label} | "
            f"Section: {m.section_title} | Cosine Sim: {m.similarity:.2f}]\n  \"{m.text}\""
            for idx, m in enumerate(evidence)
        ) or "No relevant company documentation excerpts found."

        cues_block = (
            "\n".join(f"- {cue}" for cue in deterministic_cues)
            if deterministic_cues
            else "None detected."
        )

        system_prompt = (
            "You are an expert enterprise compliance and technical requirements auditor. "
            "Your job is to perform an evidence-based semantic gap analysis comparing a "
            "Client Requirement against Company Documentation excerpts.\n"
            "Rules:\n"
            "1. Base your judgment strictly on the provided Client Requirement and Company Evidence.\n"
            "2. Do NOT rely only on similarity scores; check scope, obligations, numbers, SLAs, "
            "frequencies, standards, exceptions, and contradictions.\n"
            "3. Choose exactly one classification from: "
            "'Covered', 'Partially Covered', 'Missing', 'Conflicting'.\n"
            "   - Covered: Company evidence clearly and fully satisfies the requirement.\n"
            "   - Partially Covered: Company evidence addresses part of the requirement but omits "
            "important constraints, metrics, scope, or sub-requirements.\n"
            "   - Missing: No relevant or sufficient company evidence satisfies the requirement.\n"
            "   - Conflicting: Company evidence directly contradicts the requirement (e.g., weaker SLA, "
            "incompatible policy, opposite behavior, conflicting timeframe/standard).\n"
            "4. Choose severity from: 'Critical', 'High', 'Medium', 'Low'. "
            "(Use 'Low' if Covered.)\n"
            "5. Output ONLY valid JSON with keys: classification, severity, matched_excerpts "
            "(array of verbatim short quotes from the evidence), explanation, recommended_action."
        )

        user_prompt = (
            f"CLIENT REQUIREMENT ({client_chunk.chunk_id} | {client_chunk.doc_name} | "
            f"{client_chunk.location_label} | Section: {client_chunk.section_title}):\n"
            f"\"{client_chunk.text}\"\n\n"
            f"RETRIEVED COMPANY EVIDENCE:\n{evidence_block}\n\n"
            f"AUTOMATED DISCREPANCY CUES:\n{cues_block}\n\n"
            "Return JSON now."
        )

        raw = self._chat(system_prompt=system_prompt, user_prompt=user_prompt, expect_json=True)
        parsed = _extract_json_object(raw)

        classification = str(parsed.get("classification", STATUS_PARTIAL)).strip()
        if classification not in VALID_CLIENT_STATUSES:
            # Normalize close variants
            lower = classification.lower()
            if "conflict" in lower or "contradict" in lower:
                classification = STATUS_CONFLICTING
            elif "miss" in lower:
                classification = STATUS_MISSING
            elif "part" in lower:
                classification = STATUS_PARTIAL
            elif "cover" in lower:
                classification = STATUS_COVERED
            else:
                classification = STATUS_PARTIAL

        severity = str(parsed.get("severity", SEVERITY_MEDIUM)).strip().title()
        if severity not in ALL_SEVERITIES:
            severity = SEVERITY_LOW if classification == STATUS_COVERED else SEVERITY_MEDIUM
        if classification == STATUS_COVERED and severity not in {SEVERITY_LOW, SEVERITY_INFO}:
            severity = SEVERITY_LOW

        excerpts = parsed.get("matched_excerpts", [])
        if isinstance(excerpts, str):
            excerpts = [excerpts] if excerpts.strip() else []
        elif not isinstance(excerpts, list):
            excerpts = []
        excerpts = [str(e).strip() for e in excerpts if str(e).strip()][:3]

        explanation = str(parsed.get("explanation", "")).strip()
        recommended_action = str(parsed.get("recommended_action", "")).strip()

        return {
            "classification": classification,
            "severity": severity,
            "matched_excerpts": excerpts,
            "explanation": explanation or "Evaluated against retrieved company evidence.",
            "recommended_action": recommended_action
            or (
                "No remediation required; maintain existing documentation alignment."
                if classification == STATUS_COVERED
                else "Update company documentation to explicitly address this requirement."
            ),
        }

    def evaluate_additional_clause(
        self,
        company_chunk: DocumentChunk,
        nearest_client_matches: List[EvidenceMatch],
    ) -> Dict[str, Any]:
        """Explain an unmatched company clause classified as Additional."""
        nearest_block = "\n".join(
            f"- [Client Ref: {m.doc_name} | Sim: {m.similarity:.2f}] \"{m.text}\""
            for m in nearest_client_matches
        ) or "No close client requirement found."

        system_prompt = (
            "You are auditing Company Documentation clauses that did not match any Client Requirement "
            "closely. Determine whether this clause represents an Additional capability/commitment "
            "beyond client requirements, and explain its impact concisely.\n"
            "Return ONLY valid JSON with keys: severity ('Info' or 'Low' or 'Medium'), "
            "explanation, recommended_action."
        )
        user_prompt = (
            f"COMPANY CLAUSE ({company_chunk.chunk_id} | {company_chunk.doc_name} | "
            f"Section: {company_chunk.section_title}):\n\"{company_chunk.text}\"\n\n"
            f"CLOSEST CLIENT CONTEXT:\n{nearest_block}\n\n"
            "Return JSON now."
        )

        raw = self._chat(system_prompt=system_prompt, user_prompt=user_prompt, expect_json=True)
        parsed = _extract_json_object(raw)

        severity = str(parsed.get("severity", SEVERITY_INFO)).strip().title()
        if severity not in {SEVERITY_INFO, SEVERITY_LOW, SEVERITY_MEDIUM, SEVERITY_HIGH}:
            severity = SEVERITY_INFO

        return {
            "classification": STATUS_ADDITIONAL,
            "severity": severity,
            "explanation": str(parsed.get("explanation", "")).strip()
            or "Company documentation includes an additional capability or commitment not requested in client documentation.",
            "recommended_action": str(parsed.get("recommended_action", "")).strip()
            or "Confirm with the client whether this additional capability should be retained as a value-add or scoped out.",
        }

    def generate_executive_summary(
        self,
        company_docs: List[str],
        client_docs: List[str],
        metrics: Dict[str, Any],
        findings: List[GapFinding],
    ) -> str:
        """Produce a concise, actionable executive summary from the analyzed findings."""
        priority_gaps = [
            f"- [{f.classification} | {f.severity}] ({f.source_doc}): {f.requirement_text[:160]} -> {f.explanation[:180]}"
            for f in findings
            if f.classification in {STATUS_CONFLICTING, STATUS_MISSING, STATUS_PARTIAL}
        ][:8]

        gaps_text = "\n".join(priority_gaps) if priority_gaps else "No significant gaps identified."

        system_prompt = (
            "You are a senior solutions architect writing an executive summary for a Semantic Gap Analysis report. "
            "Be objective, concise (2 short paragraphs plus 3 bullet takeaways), and reference only the provided metrics and findings."
        )
        user_prompt = (
            f"Company Documents: {', '.join(company_docs)}\n"
            f"Client Documents: {', '.join(client_docs)}\n"
            f"Metrics: {json.dumps(metrics)}\n\n"
            f"Top Gaps & Conflicts:\n{gaps_text}\n\n"
            "Write a clear executive summary suitable for leadership and PDF reporting."
        )
        return self._chat(system_prompt=system_prompt, user_prompt=user_prompt, expect_json=False).strip()
