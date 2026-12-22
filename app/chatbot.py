"""Optional Gemini chatbot integration with privacy-conscious context."""

from __future__ import annotations

import json
import logging
import math
import os
import re
from typing import Any

import streamlit as st

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
logger = logging.getLogger(__name__)


def get_gemini_config() -> tuple[str | None, str]:
    """Read credentials from Streamlit secrets or environment variables."""
    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    try:
        api_key = api_key or st.secrets.get("GEMINI_API_KEY")
        model = st.secrets.get("GEMINI_MODEL", model)
    except (FileNotFoundError, KeyError, RuntimeError):
        pass
    return api_key, model


def build_analysis_summary(analysis: dict[str, Any], career: str) -> str:
    """Create minimized context; never include the original resume."""
    recommendations = [item["career"] for item in analysis["recommendations"]]
    gap = analysis["skill_gaps"][career]
    context = {
        "career_recommendations": recommendations,
        "selected_career": career,
        "skills": {
            "detected_skills": gap["detected_skills"],
            "matched_skills": gap["matched_skills"],
            "missing_skills": gap["missing_skills"],
            "additional_skills": gap["additional_skills"],
            "skill_match_percentage": gap["match_percentage"],
            "reference_skills": gap["reference_skills"],
        },
    }
    return json.dumps(context, ensure_ascii=False, indent=2)


def _read_analysis_context(analysis_summary: str) -> dict[str, Any]:
    try:
        context = json.loads(analysis_summary)
    except (TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError("The current career analysis context is invalid.") from exc

    if not isinstance(context, dict) or not isinstance(context.get("skills"), dict):
        raise RuntimeError("The current career analysis context is incomplete.")

    skills = context["skills"]
    list_fields = (
        "detected_skills",
        "matched_skills",
        "missing_skills",
        "additional_skills",
        "reference_skills",
    )
    skill_sets: dict[str, set[str]] = {}
    for field in list_fields:
        values = skills.get(field)
        if (
            not isinstance(values, list)
            or not all(isinstance(value, str) for value in values)
            or len(values) != len(set(values))
        ):
            raise RuntimeError(f"The current analysis has invalid {field} data.")
        skill_sets[field] = set(values)

    if (
        not isinstance(context.get("selected_career"), str)
        or not isinstance(context.get("career_recommendations"), list)
        or not all(
            isinstance(career, str)
            for career in context["career_recommendations"]
        )
    ):
        raise RuntimeError("The current career analysis context is incomplete.")

    detected = skill_sets["detected_skills"]
    matched = skill_sets["matched_skills"]
    missing = skill_sets["missing_skills"]
    additional = skill_sets["additional_skills"]
    reference = skill_sets["reference_skills"]
    if (
        matched | additional != detected
        or matched & additional
        or not matched <= reference
        or missing != reference - detected
    ):
        raise RuntimeError("The current analysis skill categories are inconsistent.")

    percentage = skills.get("skill_match_percentage")
    expected_percentage = 100 * len(matched) / len(reference) if reference else 0.0
    if (
        not isinstance(percentage, (int, float))
        or isinstance(percentage, bool)
        or not math.isclose(percentage, expected_percentage, abs_tol=1e-9)
    ):
        raise RuntimeError("The current analysis skill-match percentage is invalid.")
    return context


_STATUS_CLAIM_RE = re.compile(
    r"\b(?:matched|missing|detected|additional|not detected|already have|"
    r"already possess|already use|already know|not missing|existing skill|"
    r"present in your resume|skill gap)\b",
    re.IGNORECASE,
)
_SKILL_POSSESSION_CLAIM_RE = re.compile(
    r"\b(?:already|existing strength|your strength|current strength|"
    r"proficient in|experienced with|have experience with|you have|"
    r"you possess|you use|you know|demonstrated experience)\b",
    re.IGNORECASE,
)


def _contains_skill_name(text: str, skills: set[str]) -> bool:
    return any(
        re.search(rf"(?<!\w){re.escape(skill)}(?!\w)", text, re.IGNORECASE)
        for skill in skills
    )


def _find_skill_mentions(text: str, skills: set[str]) -> list[tuple[int, int, str]]:
    """Find non-overlapping skill phrases, preferring the longest phrase."""
    mentions: list[tuple[int, int, str]] = []
    sorted_skills = sorted(skills, key=lambda skill: (-len(skill), skill))
    for skill in sorted_skills:
        escaped_skill = re.escape(skill).replace(r"\ ", r"\s+")
        pattern = re.compile(
            rf"(?<!\w){escaped_skill}(?!\w)",
            flags=re.IGNORECASE,
        )
        for match in pattern.finditer(text):
            if any(
                match.start() < existing_end and match.end() > existing_start
                for existing_start, existing_end, _ in mentions
            ):
                continue
            mentions.append((match.start(), match.end(), skill))
    return sorted(mentions)


_LEARNING_RECOMMENDATION_BEFORE_RE = re.compile(
    r"\b(?:learn|study|practice|master|improve|develop|strengthen|"
    r"train(?: in| on)?|work on|focus on|build skills in|gain experience in|"
    r"take (?:a )?course in|complete (?:a )?(?:course|exercise|project) "
    r"(?:in|on|for)|complete|do|build|create)\b"
    r"(?:\s+(?:a|an|the|your|beginner|guided|small|focused|short|"
    r"practical))*\s*$",
    re.IGNORECASE,
)
_LEARNING_RECOMMENDATION_AFTER_RE = re.compile(
    r"^\s*(?:[- ]?(?:focused|based)\s+)?"
    r"(?:course|tutorial|exercise|project|practice|training|lesson|module|"
    r"learning)\b",
    re.IGNORECASE,
)


def _find_recommended_existing_skills(
    text: str,
    current_skill: str | None,
    all_skills: set[str],
) -> list[str]:
    """Return existing skills that appear as learning targets, not context."""
    recommended: list[str] = []
    for start, end, skill in _find_skill_mentions(text, all_skills):
        if skill == current_skill:
            continue
        before = text[max(0, start - 100) : start]
        after = text[end : end + 80]
        if (
            _LEARNING_RECOMMENDATION_BEFORE_RE.search(before)
            or _LEARNING_RECOMMENDATION_AFTER_RE.search(after)
        ):
            recommended.append(skill)
    return recommended


def _build_python_fact_correction(
    question: str,
    context: dict[str, Any],
) -> str:
    skills = context["skills"]
    matched = set(skills["matched_skills"])
    missing = set(skills["missing_skills"])
    additional = set(skills["additional_skills"])
    detected = set(skills["detected_skills"])
    all_skills = matched | missing | additional
    current_percentage = float(skills["skill_match_percentage"])

    corrections: list[str] = []
    score_claim = re.search(
        r"\b(?:skill\s*)?match(?:ed)?(?:\s*(?:is|of|:|=))?\s*"
        r"(\d+(?:\.\d+)?)\s*%",
        question,
        re.IGNORECASE,
    )
    if score_claim:
        claimed_percentage = float(score_claim.group(1))
        if not math.isclose(claimed_percentage, current_percentage, abs_tol=1e-9):
            corrections.append(
                f"Calculated skill match correction: the Python analysis is "
                f"{current_percentage:.1f}%, not {claimed_percentage:.1f}%."
            )

    claimed_known_skills = {
        skill
        for start, end, skill in _find_skill_mentions(question, all_skills)
        if re.search(
            r"\b(?:i(?:'m| am)?\s*)?(?:already\s*)?"
            r"(?:know|can use|use|have|possess|have experience with)\b",
            question[max(0, start - 40) : start],
            re.IGNORECASE,
        )
    }
    if claimed_known_skills:
        corrections.append(
            "Self-reported skills: "
            + ", ".join(sorted(claimed_known_skills))
            + ". These claims are acknowledged separately and have not changed "
            "the Python analysis."
        )

    claimed_missing_skills = {
        skill
        for start, end, skill in _find_skill_mentions(question, all_skills)
        if re.search(
            r"\b(?:missing|not detected|need to learn|recommend(?:ed)? as)\b",
            question[max(0, start - 80) : end + 80],
            re.IGNORECASE,
        )
    }
    falsely_missing = claimed_missing_skills & matched
    if falsely_missing:
        corrections.append(
            "Skill-category correction: "
            + ", ".join(sorted(falsely_missing))
            + " are matched skills in the current Python analysis, not missing."
        )

    if corrections:
        corrections.extend(
            [
                "Python-generated skill categories: "
                f"detected {', '.join(sorted(detected)) or 'None'}; "
                f"matched {', '.join(sorted(matched)) or 'None'}; "
                f"missing {', '.join(sorted(missing)) or 'None'}; "
                f"additional {', '.join(sorted(additional)) or 'None'}.",
                "Resume keyword detection is not verified proficiency. A skill "
                "claim must be validated through evidence or reanalysis.",
            ]
        )
        return "**Python analysis correction**\n\n" + "\n".join(
            f"- {correction}" for correction in corrections
        )
    return ""


def _build_gemini_response_format(context: dict[str, Any]) -> list[dict[str, Any]]:
    missing_skills = context["skills"]["missing_skills"]
    missing_count = len(missing_skills)
    skill_schema: dict[str, Any] = {"type": "string"}
    if missing_skills:
        skill_schema["enum"] = missing_skills

    def skill_array_schema() -> dict[str, Any]:
        return {
            "type": "array",
            "items": skill_schema,
            "minItems": missing_count,
            "maxItems": missing_count,
        }

    detail_fields = {
        "skill": skill_schema,
        "why_learn": {"type": "string"},
        "what_to_practice": {"type": "string"},
        "practical_project": {"type": "string"},
    }
    conversation_schema = {
        "type": "object",
        "properties": {
            "response_type": {"type": "string", "enum": ["conversation"]},
            "answer": {"type": "string"},
        },
        "required": ["response_type", "answer"],
        "additionalProperties": False,
    }
    roadmap_schema = {
        "type": "object",
        "properties": {
            "response_type": {"type": "string", "enum": ["roadmap"]},
            "learning_priorities": skill_array_schema(),
            "reason": {"type": "string"},
            "suggested_exercise": {"type": "string"},
            "learning_order": skill_array_schema(),
            "skill_details": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": detail_fields,
                    "required": list(detail_fields),
                    "additionalProperties": False,
                },
                "minItems": missing_count,
                "maxItems": missing_count,
            },
        },
        "required": [
            "response_type",
            "learning_priorities",
            "reason",
            "suggested_exercise",
            "learning_order",
            "skill_details",
        ],
        "additionalProperties": False,
    }
    response_schema = {"oneOf": [conversation_schema, roadmap_schema]}
    return [
        {
            "type": "text",
            "mime_type": "application/json",
            "schema": response_schema,
        }
    ]


def _parse_gemini_json(response_text: str) -> dict[str, Any]:
    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError("Gemini returned an empty response.")

    json_text = response_text.strip()
    fenced_json = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        json_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced_json:
        json_text = fenced_json.group(1).strip()
    try:
        response = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise ValueError("Gemini response was not valid JSON.") from exc
    if not isinstance(response, dict):
        raise ValueError("Gemini response was not a JSON object.")
    return response


def _validate_gemini_response(
    response_text: str,
    context: dict[str, Any],
) -> dict[str, Any]:
    response = _parse_gemini_json(response_text)

    response_type = response.get("response_type")
    if response_type == "conversation":
        if set(response) != {"response_type", "answer"} or not isinstance(
            response["answer"], str
        ) or not response["answer"].strip():
            raise ValueError("Gemini returned an invalid conversational response.")
        return response

    if response_type != "roadmap" or set(response) != {
        "response_type",
        "learning_priorities",
        "reason",
        "suggested_exercise",
        "learning_order",
        "skill_details",
    }:
        raise ValueError("Gemini response did not match the required format.")

    skills = context["skills"]
    all_skill_names = set().union(
        *(
            set(skills[field])
            for field in (
                "detected_skills",
                "matched_skills",
                "missing_skills",
                "additional_skills",
                "reference_skills",
            )
        )
    )
    missing_skills = set(skills["missing_skills"])
    for field in ("learning_priorities", "learning_order"):
        values = response[field]
        if (
            not isinstance(values, list)
            or not all(isinstance(value, str) for value in values)
            or len(values) != len(set(values))
        ):
            raise ValueError(f"Gemini returned malformed {field}.")
        if not set(values) <= missing_skills:
            raise ValueError(
                f"Gemini included a skill outside Python missing_skills in {field}."
            )
        if set(values) != missing_skills:
            raise ValueError(
                f"Gemini {field} did not cover exactly Python missing_skills."
            )

    for field in ("reason", "suggested_exercise"):
        value = response[field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Gemini returned an empty or invalid {field}.")
        if (
            _STATUS_CLAIM_RE.search(value)
            or _SKILL_POSSESSION_CLAIM_RE.search(value)
        ):
            raise ValueError(f"Gemini made a skill-status claim in {field}.")
        text_without_career_names = value
        for career in (
            context["selected_career"],
            *context["career_recommendations"],
        ):
            text_without_career_names = re.sub(
                re.escape(career),
                "",
                text_without_career_names,
                flags=re.IGNORECASE,
            )
        recommended_existing_skills = _find_recommended_existing_skills(
            text_without_career_names,
            None,
            all_skill_names,
        )
        if recommended_existing_skills:
            conflicting_skill = recommended_existing_skills[0]
            raise ValueError(
                f"Gemini recommended existing skill '{conflicting_skill}' "
                f"in {field}."
            )

    details = response["skill_details"]
    if not isinstance(details, list):
        raise ValueError("Gemini returned malformed skill_details.")
    if len(details) != len(missing_skills):
        raise ValueError(
            "Gemini skill_details count did not match Python missing_skills."
        )
    detail_names: list[str] = []
    detail_fields = {
        "skill",
        "why_learn",
        "what_to_practice",
        "practical_project",
    }
    for detail in details:
        if (
            not isinstance(detail, dict)
            or set(detail) != detail_fields
            or not isinstance(detail["skill"], str)
        ):
            raise ValueError("Gemini returned a malformed skill detail.")
        skill = detail["skill"]
        if skill not in missing_skills:
            raise ValueError(
                "Gemini included a skill outside Python missing_skills in skill_details."
            )
        if skill in detail_names:
            raise ValueError("Gemini returned duplicate skill details.")

        career_names = [
            context["selected_career"],
            *context["career_recommendations"],
        ]
        for field in ("why_learn", "what_to_practice", "practical_project"):
            value = detail[field]
            if not isinstance(value, str) or len(value.strip()) < 20:
                raise ValueError(
                    f"Gemini returned insufficient detail for {field}."
                )
            if (
                _STATUS_CLAIM_RE.search(value)
                or _SKILL_POSSESSION_CLAIM_RE.search(value)
            ):
                raise ValueError(
                    f"Gemini made a skill-status claim in skill_details.{field}."
                )
            text_without_career_names = value
            for career in career_names:
                text_without_career_names = re.sub(
                    re.escape(career),
                    "",
                    text_without_career_names,
                    flags=re.IGNORECASE,
                )
            recommended_existing_skills = _find_recommended_existing_skills(
                text_without_career_names,
                skill,
                all_skill_names,
            )
            if recommended_existing_skills:
                conflicting_skill = recommended_existing_skills[0]
                raise ValueError(
                    f"Gemini recommended existing skill '{conflicting_skill}' "
                    f"in skill_details.{field}."
                )
        detail_names.append(skill)

    if set(detail_names) != missing_skills:
        raise ValueError(
            "Gemini skill_details did not cover exactly Python missing_skills."
        )
    return response


def _format_validated_response(
    response: dict[str, Any],
    question: str,
    context: dict[str, Any],
) -> str:
    if response["response_type"] == "conversation":
        correction = _build_python_fact_correction(question, context)
        if correction:
            response = {
                **response,
                "answer": f"{response['answer'].strip()}\n\n{correction}",
            }
    return json.dumps(response, ensure_ascii=False)


def _safe_factual_response(context: dict[str, Any], question: str) -> str:
    skills = context["skills"]
    matched = ", ".join(skills["matched_skills"]) or "None"
    missing = ", ".join(skills["missing_skills"]) or "None"
    additional = ", ".join(skills["additional_skills"]) or "None"
    detected = ", ".join(skills["detected_skills"]) or "None"
    is_roadmap_request = bool(
        re.search(
            r"\b(?:learning roadmap|per-skill learning plan|skill roadmap)\b",
            question,
            re.IGNORECASE,
        )
    )
    if is_roadmap_request:
        missing_skills = skills["missing_skills"]
        return json.dumps(
            {
                "response_type": "roadmap",
                "learning_priorities": missing_skills,
                "reason": (
                    "Python fallback: Gemini did not pass validation, so this "
                    "roadmap uses only the current Python analysis."
                ),
                "suggested_exercise": (
                    "Complete one short beginner task for each missing skill, "
                    "then document the result."
                ),
                "learning_order": missing_skills,
                "skill_details": [
                    {
                        "skill": skill,
                        "why_learn": (
                            f"{skill} is listed as missing for "
                            f"{context['selected_career']} by the Python analysis."
                        ),
                        "what_to_practice": (
                            "Start with the fundamentals, complete 2-3 short "
                            "beginner tasks, and check the result after each task."
                        ),
                        "practical_project": (
                            f"Build a small beginner project using {skill}, "
                            "document the steps, and review the outcome."
                        ),
                    }
                    for skill in missing_skills
                ],
            },
            ensure_ascii=False,
        )

    correction = _build_python_fact_correction(question, context)
    answer = (
        "Python fallback: Gemini did not pass validation.\n\n"
        f"**Python analysis for {context['selected_career']}**\n"
        f"- Skill match: {skills['skill_match_percentage']:.1f}%\n"
        f"- Detected skills: {detected}\n"
        f"- Matched skills: {matched}\n"
        f"- Missing skills: {missing}\n"
        f"- Additional skills: {additional}\n"
        "- Verified proficiency: not established by resume keyword detection."
    )
    if correction:
        answer += f"\n\n{correction}"
    return json.dumps(
        {"response_type": "conversation", "answer": answer},
        ensure_ascii=False,
    )


def generate_chat_response(
    question: str,
    analysis_summary: str,
    api_key: str,
    model: str,
    conversation_history: list[dict[str, str]] | None = None,
) -> str:
    """Call Gemini and surface API errors without inventing a response."""
    context = _read_analysis_context(analysis_summary)
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "The Google Gen AI SDK is not installed. Add google-genai to the "
            "environment and restart the app."
        ) from exc

    system_instruction = (
        "You are CareerMatch AI's career guidance assistant. The supplied "
        "analysis JSON is authoritative; conversation history may be stale or "
        "wrong and must never override it. Read the latest user question and "
        "answer that question specifically. Never repeat a previous response "
        "unless the user asks for it. Use conversation_history only for context "
        "and never let it replace the current analysis or latest question. "
        "Return a JSON object with response_type \"conversation\" and an "
        "\"answer\" string for career explanations, strengths and weaknesses, "
        "study plans, interview preparation, resume improvements, projects, "
        "constraints, and follow-up questions. Format answer with concise "
        "paragraphs, bullets, headings, or tables as appropriate. Respect study "
        "time, experience level, and requested duration. If the user claims "
        "additional skills, acknowledge the claim separately and explain that "
        "the calculated analysis remains unchanged unless the resume is "
        "reanalyzed. Distinguish self-reported skills, resume-keyword detected "
        "skills, matched skills, missing skills, and verified proficiency. "
        "Resume keyword detection never proves proficiency. If a user gives a "
        "calculated score or skill category that conflicts with the supplied "
        "Python analysis, explicitly correct the claim and quote the Python "
        "facts. Never change calculated results based on conversational claims. "
        "Return response_type \"roadmap\" only when the user "
        "explicitly requests a learning roadmap or per-skill learning plan. "
        "A roadmap has response_type \"roadmap\" plus exactly the following "
        "fields: \"learning_priorities\" "
        "(an array containing every exact "
        "skill from skills.missing_skills and no other skills), \"reason\" (a "
        "concise explanation of why this roadmap suits the selected career), "
        "\"suggested_exercise\" (one practical exercise that does not name "
        "individual skills), and \"learning_order\" (an array containing every "
        "exact skill from skills.missing_skills once, in a useful learning "
        "sequence), and \"skill_details\" (one object for every exact missing "
        "skill, with exactly \"skill\", \"why_learn\", \"what_to_practice\", "
        "and \"practical_project\" fields). Each detail must explain that "
        "specific skill's career value, give concrete beginner-friendly "
        "practice activities, and describe a realistic project. Make "
        "what_to_practice specific: include 2-3 short tasks, an input or "
        "scenario, and a result to check. Use exact spelling and cover every "
        "missing skill once. Never include a matched_skills or "
        "additional_skills item in learning_priorities, learning_order, or "
        "skill_details titles. Contextual references to existing skills are "
        "allowed in explanations only when they are used as supporting context "
        "and are not recommended as learning targets. Keep reason and "
        "suggested_exercise free of skill-status claims. Do "
        "not make status claims. Do not decide or restate skill categories. "
        "Preserve the supplied career recommendations. Do not claim to verify "
        "skills or predict job outcomes."
    )
    input_messages: list[dict[str, Any]] = [
        {
            "type": "user_input",
            "content": [
                {
                    "type": "text",
                    "text": f"Personalized career context:\n{analysis_summary}",
                }
            ],
        }
    ]
    for message in conversation_history or []:
        input_messages.append(
            {
                "type": (
                    "model_output" if message["role"] == "assistant" else "user_input"
                ),
                "content": [{"type": "text", "text": message["content"]}],
            }
        )
    input_messages.append(
        {
            "type": "user_input",
            "content": [{"type": "text", "text": question}],
        }
    )
    try:
        client = genai.Client(api_key=api_key)
        retry_instruction = ""
        validation_error = ""
        for attempt in range(2):
            request_input = list(input_messages)
            if attempt:
                retry_instruction = (
                    "Your previous response failed server-side validation: "
                    f"{validation_error} Retry using only the authoritative "
                    "analysis below and answer the latest question specifically. "
                    "Return response_type \"conversation\" with an \"answer\" "
                    "string for normal questions, or response_type \"roadmap\" "
                    "only when the latest question explicitly requests a "
                    "learning roadmap. For a roadmap, both "
                    "learning_priorities and learning_order must contain "
                    "every exact missing_skills item once and no other skill. "
                    "skill_details must contain one object for each exact "
                    "missing_skills item, with the required four string fields "
                    "and specific, useful detail. Existing skills may appear "
                    "only as contextual support, never as learning targets. "
                    "Use focused beginner tasks in what_to_practice.\n"
                    + json.dumps(context, ensure_ascii=False)
                )
                request_input.append(
                    {
                        "type": "user_input",
                        "content": [{"type": "text", "text": retry_instruction}],
                    }
                )
            interaction = client.interactions.create(
                model=model,
                input=request_input,
                system_instruction=system_instruction,
                response_format=_build_gemini_response_format(context),
                store=False,
            )
            try:
                response = _validate_gemini_response(
                    interaction.output_text,
                    context,
                )
            except ValueError as exc:
                validation_error = str(exc)
                logger.warning(
                    "Gemini roadmap validation failed on attempt %d: %s",
                    attempt + 1,
                    validation_error,
                )
                if attempt == 0:
                    continue
                return _safe_factual_response(context, question)
            return _format_validated_response(response, question, context)
        return _safe_factual_response(context, question)
    except Exception as exc:
        message = str(exc)
        if api_key:
            message = message.replace(api_key, "[redacted]")
        if "RESOURCE_EXHAUSTED" in message or "quota" in message.lower():
            raise RuntimeError(
                "Gemini usage limits have been reached. Please try again later "
                "or use a different API quota."
            ) from exc
        raise RuntimeError(f"Gemini request failed: {message}") from exc