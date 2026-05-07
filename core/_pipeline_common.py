from __future__ import annotations

from typing import Any

from core.config import CONFIG
from core.schemas import MedicalReport
from utils.preprocessing import extract_keywords, normalize_transcript


def _score_from_match(text: str, patterns: list[str], fallback: float = 0.25) -> float:
    lowered = text.lower()
    hits = sum(1 for p in patterns if p in lowered)
    return min(0.95, fallback + 0.15 * hits)


def _validate_red_flags(report: MedicalReport, transcript: str) -> MedicalReport:
    stop_words = {
        "of", "the", "a", "an", "in", "and", "or", "to", "is", "are", "was",
        "with", "for", "severe", "sudden", "acute", "potential", "possible",
    }

    lowered_transcript = normalize_transcript(transcript).lower()
    validated: list[str] = []

    for flag in (report.red_flags or []):
        flag_words = [w.strip(".,;:()") for w in flag.lower().split() if w.strip(".,;:()") not in stop_words]
        if all(word in lowered_transcript for word in flag_words if len(word) > 2):
            validated.append(flag)
        else:
            print(f"[RedFlagGuard] Removed hallucinated flag: '{flag}' not grounded in transcript.")

    report.red_flags = validated
    return report


def _extract_grounded_red_flags(transcript: str) -> list[str]:
    lowered = normalize_transcript(transcript).lower()
    return [flag for flag in CONFIG.medical_red_flags if flag in lowered]


def _build_common_llm_kwargs() -> dict[str, Any]:
    return {
        "temperature": CONFIG.default_temperature,
        "top_p": CONFIG.default_top_p,
        "max_tokens": CONFIG.default_max_tokens,
    }


def build_report(text: str, pipeline_name: str, evidence: list[str] | None = None) -> MedicalReport:
    cleaned = normalize_transcript(text)
    lowered = cleaned.lower()
    evidence = evidence or []
    keywords = extract_keywords(cleaned)

    diagnoses: list[str] = []
    confidence: list[float] = []
    medication: list[str] = []
    follow_up: list[str] = []

    patterns = [
        ("Upper respiratory infection", ["fever", "cough", "sore throat", "cold"]),
        ("Migraine", ["headache", "light sensitivity", "nausea", "throbbing"]),
        ("Gastritis / acid reflux", ["acid", "burning", "indigestion", "nausea", "stomach"]),
        ("Musculoskeletal pain", ["back pain", "joint pain", "muscle pain", "strain"]),
        ("Allergic reaction", ["rash", "itching", "swelling", "allergy"]),
    ]

    ranked = sorted(
        ((name, _score_from_match(lowered, pats)) for name, pats in patterns),
        key=lambda x: x[1],
        reverse=True,
    )

    for name, score in ranked[:3]:
        if score > 0.25:
            diagnoses.append(name)
            confidence.append(round(score, 2))

    if not diagnoses:
        diagnoses = ["Needs clinical review"]
        confidence = [0.3]

    red_flags = _extract_grounded_red_flags(cleaned)

    if "fever" in lowered:
        medication.append("Consider antipyretic/supportive care as clinically appropriate.")
    if any(k in lowered for k in ["pain", "headache", "muscle", "joint"]):
        medication.append("Analgesic/supportive treatment may be considered by a clinician.")
    if not medication:
        medication.append("Treatment should be determined by a licensed clinician.")

    if keywords:
        follow_up = [f"Can you clarify {k}?" for k in keywords[:3]]
    if not follow_up:
        follow_up = ["How long have the symptoms been present?", "Any prior medical history or medications?"]

    summary = (
        f"{pipeline_name} analysis of the transcript suggests the main symptoms involve "
        f"{', '.join(keywords[:4]) if keywords else 'unspecified symptoms'}."
    )

    if evidence:
        evidence_used = evidence
    else:
        evidence_used = [f"Observed keywords: {', '.join(keywords[:5])}" if keywords else "No strong keyword evidence found."]

    return MedicalReport(
        clinical_summary=summary,
        possible_diagnoses=diagnoses,
        confidence_scores=confidence,
        medication_suggestions=medication,
        follow_up_questions=follow_up,
        red_flags=red_flags,
        evidence_used=evidence_used,
        pipeline_name=pipeline_name,
    )


def get_llm(provider: str = "groq", model_name: str | None = None):
    common_kwargs = _build_common_llm_kwargs()

    if provider == "groq":
        try:
            from langchain_groq import ChatGroq
        except ModuleNotFoundError:
            return None
        if not CONFIG.groq_api_key:
            return None
        return ChatGroq(
            api_key=CONFIG.groq_api_key,
            model=model_name or CONFIG.fallback_model,
            **common_kwargs,
        )

    if provider == "google":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ModuleNotFoundError:
            return None
        if not CONFIG.google_api_key:
            return None
        return ChatGoogleGenerativeAI(
            api_key=CONFIG.google_api_key,
            model=model_name or CONFIG.secondary_reasoning_model,
            temperature=CONFIG.default_temperature,
            top_p=CONFIG.default_top_p,
            max_output_tokens=CONFIG.default_max_tokens,
        )

    if provider == "openrouter":
        try:
            from langchain_openai import ChatOpenAI
        except ModuleNotFoundError:
            return None
        if not CONFIG.open_router_api_key:
            return None
        return ChatOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=CONFIG.open_router_api_key,
            model=model_name or CONFIG.primary_reasoning_model,
            **common_kwargs,
        )

    return None


def _candidate_llms(pipeline_name: str) -> list[tuple[str, Any]]:
    if pipeline_name in {"cot", "agentic_rag"}:
        ordered = [
            ("groq", CONFIG.fallback_model),
            ("openrouter", CONFIG.frontier_reasoning_model),
            ("google", CONFIG.secondary_reasoning_model),
        ]
    else:
        ordered = [
            ("groq", CONFIG.fallback_model),
            ("openrouter", CONFIG.primary_reasoning_model),
            ("google", CONFIG.secondary_reasoning_model),
        ]

    candidates: list[tuple[str, Any]] = []
    for provider, model_name in ordered:
        llm = get_llm(provider, model_name)
        if llm is not None:
            candidates.append((f"{provider}:{model_name}", llm))
    return candidates


def _parse_json_fallback(llm: Any, system_msg: str, user_msg: str, reasoning_enabled: bool) -> MedicalReport:
    from langchain_core.output_parsers import PydanticOutputParser

    parser = PydanticOutputParser(pydantic_object=MedicalReport)
    fallback_sys_msg = (
        system_msg
        + "\n\nCRITICAL: You MUST output ONLY valid JSON matching this schema. "
        + "Do NOT wrap the JSON in markdown blocks if it prevents parsing. Just the JSON:\n"
        + parser.get_format_instructions()
    )

    res = llm.invoke([("system", fallback_sys_msg), ("human", user_msg)])
    text = res.content

    thoughts = ""
    if "<think>" in text and "</think>" in text:
        thoughts = text.split("<think>")[1].split("</think>")[0].strip()
        text = text.split("</think>")[-1].strip()

    import json
    import re

    json_str = text
    match = re.search(r"```(?:json)?\n?(.*?)\n?```", text, re.DOTALL)
    if match:
        json_str = match.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            json_str = text[start:end + 1]

    data = json.loads(json_str)
    report = MedicalReport(**data)

    if thoughts and reasoning_enabled:
        report.thought_process = f"### Clinical Reasoning Monologue\n{thoughts}\n\n" + (report.thought_process or "")

    return report


def _invoke_report_with_llm(llm: Any, system_msg: str, user_msg: str, reasoning_enabled: bool) -> MedicalReport:
    structured_llm = llm.with_structured_output(MedicalReport)
    try:
        report = structured_llm.invoke([
            ("system", system_msg),
            ("human", user_msg),
        ])
        if report is None:
            raise ValueError("LLM returned None for structured output")
        return report
    except Exception as first_e:
        print(f"Structured output failed ({first_e}), trying robust JSON parsing fallback...")
        return _parse_json_fallback(llm, system_msg, user_msg, reasoning_enabled)


def generate_medical_report(
    prompt: str,
    pipeline_name: str,
    context: str = "",
    system_msg_override: str | None = None,
) -> MedicalReport:
    reasoning_enabled = pipeline_name == "cot" or (
        CONFIG.include_reasoning_trace and pipeline_name in {"agentic_rag", "graph_rag"}
    )

    llm_candidates = _candidate_llms(pipeline_name)
    if not llm_candidates:
        return build_report(prompt, pipeline_name)

    try:
        if system_msg_override:
            system_msg = system_msg_override
        else:
            system_msg = (
                "You are a senior clinical physician and diagnostician. Analyze the doctor-patient transcript below "
                "and generate a complete, clinically rigorous structured medical report.\n\n"
                "=== CLINICAL REASONING FRAMEWORK ==="
                "\nStep 1 — Read the FULL transcript holistically. Note: chief complaint, duration, associated symptoms, "
                "current medications (especially hormonal/gynecological), reproductive history, lifestyle factors, and "
                "anything the doctor says that implies a diagnosis.\n"
                "Step 2 — Generate DIFFERENTIAL DIAGNOSES. You MUST provide exactly 3 diagnoses ranked by clinical probability. "
                "Base these on the COMPLETE clinical picture — not just the most obvious surface symptom. "
                "For example, if a patient is on gynecological/hormonal medications and has GI symptoms, consider "
                "medication-induced GI effects, hormonal causes, functional disorders (IBS, functional dyspepsia), "
                "or reproductive conditions, not just generic 'food intolerance'.\n"
                "Step 3 — Fill the medication_suggestions field with realistic, clinically appropriate management steps. "
                "This MUST include at least 2-3 items such as dietary modifications, specific tests to order, "
                "symptomatic treatments (e.g., antacids, antispasmodics), or referral recommendations. "
                "NEVER leave medication_suggestions empty.\n"
                "Step 4 — Follow-up questions must be specific and targeted to the top differential diagnoses. "
                "Do NOT ask generic questions like 'any medical history?'. Ask about things like: duration, triggers, "
                "associated medications, pattern of symptoms, and specific clinical signs relevant to the top diagnoses.\n\n"
                "=== ABSOLUTE RULES ===\n"
                "1. RED FLAGS: Only list in red_flags what is EXPLICITLY stated word-for-word in the transcript. "
                "Never infer or escalate. If not explicitly mentioned, return empty list.\n"
                "2. FIELD COMPLETENESS: You MUST populate ALL fields: clinical_summary, possible_diagnoses (exactly 3), "
                "confidence_scores (3 floats between 0.0 and 1.0), medication_suggestions (at least 2-3 items), "
                "follow_up_questions (at least 3 specific questions), red_flags (grounded or empty).\n"
                "3. ACCURACY: Base everything on transcript evidence. Acknowledge uncertainty with lower confidence scores "
                "rather than fabricating symptoms."
            )
            if reasoning_enabled:
                system_msg += "\n4. REASONING TRACE: Provide your step-by-step clinical reasoning in thought_process. This is visible to medical reviewers."

        user_msg = f"Transcript:\n{prompt}\n\nContext:\n{context}" if context else f"Transcript:\n{prompt}"

        report: MedicalReport | None = None
        last_error: Exception | None = None

        for candidate_name, llm in llm_candidates:
            try:
                print(f"[LLM] Trying {candidate_name} for pipeline={pipeline_name}")
                report = _invoke_report_with_llm(llm, system_msg, user_msg, reasoning_enabled)
                break
            except Exception as candidate_error:
                last_error = candidate_error
                print(f"[LLM] Candidate failed: {candidate_name} -> {candidate_error}")

        if report is None:
            if last_error is not None:
                raise last_error
            raise ValueError("No LLM candidate produced a report")

        report = _validate_red_flags(report, prompt)
        if not report.red_flags:
            report.red_flags = _extract_grounded_red_flags(prompt)
        if not reasoning_enabled:
            report.thought_process = None

        report.pipeline_name = pipeline_name
        return report
    except Exception as e:
        print(f"LLM Error in {pipeline_name}: {e}. Falling back to rule-based.")
        return build_report(prompt, pipeline_name)
