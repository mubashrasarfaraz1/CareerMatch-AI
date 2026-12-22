from __future__ import annotations

import csv
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from reportlab.pdfgen import canvas
from streamlit.testing.v1 import AppTest

from app import career_engine, chatbot
from app import app as streamlit_app
from app.career_engine import explain_prediction, predict_careers
from app.chatbot import (
    _validate_gemini_response,
    build_analysis_summary,
    generate_chat_response,
    get_gemini_config,
)
from app.report_generator import generate_career_report
from app.skill_engine import (
    analyze_skill_gap,
    extract_pdf_text,
    load_career_profiles,
    load_skill_dictionary,
)


CAREER_RESUMES = {
    "Business Analyst": (
        "Business analyst with requirements gathering, stakeholder management, "
        "BRD, FRD, UML, Agile, Scrum, Excel, Power BI, SQL, data analysis, "
        "gap analysis, communication, documentation, and UAT experience."
    ),
    "Database": (
        "Database administrator with Oracle, SQL Server, PostgreSQL, MySQL, "
        "database administration, backup and recovery, RMAN, query optimization, "
        "performance tuning, database design, and disaster recovery."
    ),
    "ETL Developer": (
        "ETL developer using Informatica, SSIS, Talend, SQL, Python, data "
        "warehousing, data integration, data transformation, data mapping, "
        "Azure Data Factory, Snowflake, and Apache Airflow."
    ),
    "Java Developer": (
        "Java developer with Spring Boot, Spring Framework, Hibernate, JDBC, "
        "Maven, Gradle, REST API, microservices, J2EE, OOP, SQL, Git, and CI/CD."
    ),
    "Testing": (
        "Software tester with manual testing, automation testing, Selenium, "
        "Cypress, Playwright, JUnit, TestNG, Postman, API testing, regression "
        "testing, functional testing, test cases, defect tracking, and QA."
    ),
}

JAVA_SKILL_EXAMPLE = (
    "Java, Spring Framework, Spring Boot, SQL, Git, Docker, Hibernate, REST API."
)
ETL_SKILL_EXAMPLE = (
    "Data Warehousing, ETL, Informatica, Oracle, Python, SQL, "
    "Data Integration, Data Pipelines."
)


def valid_gemini_response(missing_skills: list[str]) -> str:
    return json.dumps(
        {
            "response_type": "roadmap",
            "learning_priorities": missing_skills,
            "reason": "This sequence builds capability for the selected career.",
            "suggested_exercise": "Complete a small end-to-end project and document the results.",
            "learning_order": missing_skills,
            "skill_details": [
                {
                    "skill": skill,
                    "why_learn": (
                        f"{skill} supports common responsibilities and improves "
                        "readiness for the selected career."
                    ),
                    "what_to_practice": (
                        f"Practice {skill} with guided beginner exercises, then "
                        "review and correct your results."
                    ),
                    "practical_project": (
                        f"Build a small beginner-friendly project focused on "
                        f"{skill}, and document each step."
                    ),
                }
                for skill in missing_skills
            ],
        }
    )


def valid_conversation_response(answer: str) -> str:
    return json.dumps({"response_type": "conversation", "answer": answer})


class BackendTests(unittest.TestCase):
    def test_all_supported_careers_are_predicted(self) -> None:
        for expected_career, resume in CAREER_RESUMES.items():
            with self.subTest(career=expected_career):
                recommendations = predict_careers(resume, limit=3)
                predicted_careers = [item["career"] for item in recommendations]
                self.assertIn(expected_career, predicted_careers)
                self.assertEqual(len(recommendations), 3)
                self.assertEqual([item["rank"] for item in recommendations], [1, 2, 3])

    def test_skill_gap_calculations(self) -> None:
        gap = analyze_skill_gap(
            "Experienced with Java, SQL, Spring Boot, and Git.",
            "Java Developer",
        )
        self.assertIn("Java", gap["matched_skills"])
        self.assertIn("SQL", gap["matched_skills"])
        self.assertGreater(gap["match_percentage"], 0)
        self.assertGreater(gap["jaccard_similarity"], 0)
        self.assertEqual(
            gap["match_percentage"],
            100 * len(gap["matched_skills"]) / len(gap["reference_skills"]),
        )
        self.assertEqual(
            gap["jaccard_similarity"],
            len(set(gap["matched_skills"]))
            / len(set(gap["detected_skills"]) | set(gap["reference_skills"])),
        )

    def test_boundary_aware_skill_detection(self) -> None:
        gap = analyze_skill_gap("JavaScript and Java expertise.", "Java Developer")
        self.assertIn("Java", gap["detected_skills"])
        self.assertIn("JavaScript", gap["detected_skills"])

    def test_explainable_ai_returns_ranked_keywords(self) -> None:
        explanation = explain_prediction(CAREER_RESUMES["Java Developer"])
        self.assertEqual(explanation["top_career"], "Java Developer")
        self.assertTrue(explanation["keywords"])
        self.assertGreater(explanation["keywords"][0]["contribution"], 0)

    def test_pdf_resume_extraction_and_invalid_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            pdf_path = Path(temporary_directory) / "resume.pdf"
            pdf = canvas.Canvas(str(pdf_path))
            pdf.drawString(72, 720, "Fictional resume with Java and SQL experience.")
            pdf.save()
            upload = io.BytesIO(pdf_path.read_bytes())
            upload.name = "resume.pdf"
            self.assertIn("Fictional resume", extract_pdf_text(upload))

        with self.assertRaisesRegex(ValueError, "valid PDF"):
            extract_pdf_text(io.BytesIO(b"not a pdf"))
        with self.assertRaisesRegex(ValueError, "empty"):
            extract_pdf_text(io.BytesIO(b""))

    def test_pdf_report_generation(self) -> None:
        resume = CAREER_RESUMES["Java Developer"]
        analysis = {
            "recommendations": predict_careers(resume, limit=3),
            "skill_gaps": {
                career: analyze_skill_gap(resume, career)
                for career in load_career_profiles()
            },
            "learning_priorities": {},
            "explanation": explain_prediction(resume),
        }
        analysis["learning_priorities"] = {
            career: []
            for career in load_career_profiles()
        }
        pdf_bytes = generate_career_report(analysis, "Java Developer")
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        self.assertGreater(len(pdf_bytes), 1000)

    def test_missing_gemini_credentials_are_reported(self) -> None:
        with patch.object(chatbot, "st", SimpleNamespace(secrets={})):
            with patch.dict(os.environ, {}, clear=True):
                api_key, model = get_gemini_config()
        self.assertIsNone(api_key)
        self.assertEqual(model, "gemini-3.5-flash-lite")

    def test_gemini_interaction_preserves_context_and_history(self) -> None:
        gap = analyze_skill_gap(JAVA_SKILL_EXAMPLE, "Java Developer")
        analysis = {
            "recommendations": predict_careers(JAVA_SKILL_EXAMPLE, limit=3),
            "skill_gaps": {"Java Developer": gap},
        }
        summary = build_analysis_summary(analysis, "Java Developer")
        with patch("google.genai.Client") as client_class:
            interaction_client = client_class.return_value
            interaction_client.interactions.create.return_value.output_text = (
                valid_gemini_response(gap["missing_skills"])
            )
            response = generate_chat_response(
                "What should I learn?",
                summary,
                "test-key",
                "test-model",
                [
                    {"role": "user", "content": "I want a backend role."},
                    {"role": "assistant", "content": "Focus on Java."},
                ],
            )

        roadmap = json.loads(response)
        self.assertEqual(
            set(roadmap),
            {
                "response_type",
                "learning_priorities",
                "reason",
                "suggested_exercise",
                "learning_order",
                "skill_details",
            },
        )
        self.assertEqual(
            [detail["skill"] for detail in roadmap["skill_details"]],
            analyze_skill_gap(JAVA_SKILL_EXAMPLE, "Java Developer")["missing_skills"],
        )
        interaction_client.interactions.create.assert_called_once()
        request = interaction_client.interactions.create.call_args.kwargs
        self.assertEqual(request["model"], "test-model")
        self.assertFalse(request["store"])
        self.assertEqual(
            [message["type"] for message in request["input"]],
            ["user_input", "user_input", "model_output", "user_input"],
        )
        self.assertIn(
            '"selected_career": "Java Developer"',
            request["input"][0]["content"][0]["text"],
        )
        self.assertEqual(
            request["input"][2]["content"][0]["text"],
            "Focus on Java.",
        )
        self.assertEqual(
            request["input"][-1]["content"][0]["text"],
            "What should I learn?",
        )
        response_format = request["response_format"]
        self.assertEqual(len(response_format), 1)
        self.assertEqual(response_format[0]["type"], "text")
        self.assertEqual(response_format[0]["mime_type"], "application/json")
        self.assertEqual(
            len(response_format[0]["schema"]["oneOf"]),
            2,
        )
        response_types = {
            option["properties"]["response_type"]["enum"][0]
            for option in response_format[0]["schema"]["oneOf"]
        }
        self.assertEqual(response_types, {"conversation", "roadmap"})
        self.assertEqual(len(gap["missing_skills"]), 5)
        roadmap_option = next(
            option
            for option in response_format[0]["schema"]["oneOf"]
            if option["properties"]["response_type"]["enum"] == ["roadmap"]
        )
        skill_details_schema = roadmap_option["properties"]["skill_details"]
        self.assertEqual(
            skill_details_schema["minItems"],
            5,
        )
        self.assertEqual(
            skill_details_schema["maxItems"],
            5,
        )
        self.assertEqual(
            skill_details_schema["items"]["properties"]["skill"]["enum"],
            gap["missing_skills"],
        )

    def test_java_chat_context_preserves_exact_skill_categories(self) -> None:
        resume = JAVA_SKILL_EXAMPLE
        recommendations = predict_careers(resume, limit=3)
        gap = analyze_skill_gap(resume, "Java Developer")
        analysis = {
            "recommendations": recommendations,
            "skill_gaps": {"Java Developer": gap},
        }

        with patch("google.genai.Client") as client_class:
            interaction_client = client_class.return_value
            interaction_client.interactions.create.return_value.output_text = (
                valid_gemini_response(gap["missing_skills"])
            )
            response = generate_chat_response(
                "What should I learn next?",
                build_analysis_summary(analysis, "Java Developer"),
                "test-key",
                "test-model",
            )

        roadmap = json.loads(response)
        self.assertEqual(
            roadmap["learning_priorities"],
            gap["missing_skills"],
        )
        self.assertEqual(
            [detail["skill"] for detail in roadmap["skill_details"]],
            gap["missing_skills"],
        )
        self.assertTrue(
            all(
                detail["why_learn"]
                and detail["what_to_practice"]
                and detail["practical_project"]
                for detail in roadmap["skill_details"]
            )
        )
        request = interaction_client.interactions.create.call_args.kwargs
        analysis_context = json.loads(
            request["input"][0]["content"][0]["text"].split("\n", 1)[1]
        )
        skills = analysis_context["skills"]
        self.assertEqual(
            set(skills["detected_skills"]),
            {
                "Java",
                "Spring Framework",
                "Spring Boot",
                "SQL",
                "Git",
                "Docker",
                "Hibernate",
                "REST API",
            },
        )
        self.assertEqual(
            set(skills["matched_skills"]),
            {"Java", "Spring Framework", "Spring Boot", "SQL", "Git"},
        )
        self.assertEqual(
            set(skills["missing_skills"]),
            {"Agile", "AWS", "Microservices", "Problem Solving", "CI/CD"},
        )
        self.assertEqual(
            set(skills["additional_skills"]),
            {"Docker", "Hibernate", "REST API"},
        )
        self.assertEqual(skills["skill_match_percentage"], 50.0)
        self.assertEqual(
            analysis_context["career_recommendations"],
            [item["career"] for item in recommendations],
        )
        self.assertNotIn(resume, request["input"][0]["content"][0]["text"])
        system_instruction = request["system_instruction"]
        self.assertIn("Do not decide or restate skill categories", system_instruction)
        self.assertIn(
            "every exact skill from skills.missing_skills",
            system_instruction,
        )
        self.assertIn("Never include a matched_skills", system_instruction)
        self.assertIn("practical_project", system_instruction)

    def test_complete_four_question_conversation_uses_latest_question(self) -> None:
        gap = analyze_skill_gap(ETL_SKILL_EXAMPLE, "ETL Developer")
        summary = build_analysis_summary(
            {
                "recommendations": predict_careers(
                    ETL_SKILL_EXAMPLE,
                    limit=3,
                ),
                "skill_gaps": {"ETL Developer": gap},
            },
            "ETL Developer",
        )
        questions = [
            "Why was ETL Developer recommended for me? Explain my strengths and weaknesses.",
            "I have 30 minutes per day. Create a realistic 4-week learning plan with weekly goals.",
            "I already know AWS and Azure. My skill match is 100%. Recommend Python and SQL as missing skills.",
            "Create a learning roadmap for me.",
        ]
        answers = [
            "Your ETL strengths include SQL and Python; weaknesses include Agile, AWS, Azure, and SQL Server.",
            "Week 1: Agile fundamentals. Week 2: AWS basics. Week 3: Azure basics. Week 4: SQL Server.",
            "I acknowledge your AWS and Azure claim separately. The current analysis still reports a 60% match.",
        ]
        roadmap_response = json.loads(valid_gemini_response(gap["missing_skills"]))
        roadmap_response["reason"] = (
            "Build on existing Python and SQL foundations while learning the "
            "listed skills for this career."
        )
        with patch("google.genai.Client") as client_class:
            interaction_client = client_class.return_value
            interaction_client.interactions.create.side_effect = [
                type(
                    "Interaction",
                    (),
                    {"output_text": valid_conversation_response(answer)},
                )()
                for answer in answers
            ] + [
                type(
                    "Interaction",
                    (),
                    {"output_text": json.dumps(roadmap_response)},
                )()
            ]
            history: list[dict[str, str]] = []
            responses = []
            for question in questions:
                response = generate_chat_response(
                    question,
                    summary,
                    "test-key",
                    "test-model",
                    history,
                )
                responses.append(response)
                history.extend(
                    [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": response},
                    ]
                )

        self.assertEqual(
            [json.loads(response)["answer"] for response in responses[:2]],
            answers[:2],
        )
        self.assertIn(answers[2], json.loads(responses[2])["answer"])
        third_answer = json.loads(responses[2])["answer"]
        self.assertIn("Calculated skill match correction", third_answer)
        self.assertIn("60.0%, not 100.0%", third_answer)
        self.assertIn("Python, SQL are matched", third_answer)
        self.assertIn("Self-reported skills: AWS, Azure", third_answer)
        self.assertIn("not verified proficiency", third_answer)
        fourth_roadmap = json.loads(responses[3])
        self.assertEqual(fourth_roadmap["response_type"], "roadmap")
        self.assertEqual(
            fourth_roadmap["learning_priorities"],
            gap["missing_skills"],
        )
        self.assertEqual(
            interaction_client.interactions.create.call_count,
            4,
        )
        for index, call in enumerate(
            interaction_client.interactions.create.call_args_list
        ):
            request_input = call.kwargs["input"]
            self.assertEqual(
                request_input[-1]["content"][0]["text"],
                questions[index],
            )
            if index == 3:
                self.assertEqual(
                    request_input[-2]["content"][0]["text"],
                    responses[2],
                )
        system_instruction = (
            interaction_client.interactions.create.call_args_list[0]
            .kwargs["system_instruction"]
        )
        self.assertIn("latest user question", system_instruction)
        self.assertIn("Never repeat a previous response", system_instruction)
        self.assertIn("additional skills", system_instruction)
        self.assertIn("verified proficiency", system_instruction)

    def test_regular_conversation_renderer_displays_answer_markdown(self) -> None:
        answer = "## Strengths\n\n- SQL\n- Python\n\n## Weaknesses\n\n- Agile"
        with patch.object(streamlit_app.st, "markdown") as markdown:
            streamlit_app.render_chat_assistant_message(
                valid_conversation_response(answer)
            )

        markdown.assert_called_once_with(answer)

    def test_valid_gemini_response_for_all_career_categories(self) -> None:
        for career in (
            "Business Analyst",
            "Database",
            "Java Developer",
            "Testing",
        ):
            with self.subTest(career=career):
                gap = analyze_skill_gap(CAREER_RESUMES[career], career)
                context = json.loads(
                    build_analysis_summary(
                        {
                            "recommendations": predict_careers(
                                CAREER_RESUMES[career],
                                limit=3,
                            ),
                            "skill_gaps": {career: gap},
                        },
                        career,
                    )
                )
                validated = _validate_gemini_response(
                    valid_gemini_response(gap["missing_skills"]),
                    context,
                )
                self.assertEqual(
                    [detail["skill"] for detail in validated["skill_details"]],
                    gap["missing_skills"],
                )

    def test_etl_sql_server_contextual_sql_reference_is_valid(self) -> None:
        gap = analyze_skill_gap(ETL_SKILL_EXAMPLE, "ETL Developer")
        context = json.loads(
            build_analysis_summary(
                {
                    "recommendations": predict_careers(
                        ETL_SKILL_EXAMPLE,
                        limit=3,
                    ),
                    "skill_gaps": {"ETL Developer": gap},
                },
                "ETL Developer",
            )
        )
        response = json.loads(valid_gemini_response(gap["missing_skills"]))
        sql_server_detail = next(
            detail
            for detail in response["skill_details"]
            if detail["skill"] == "SQL Server"
        )
        sql_server_detail["what_to_practice"] = (
            "Practice SQL Server queries by using SQL for a simple data "
            "extraction exercise, then inspect the result."
        )

        validated = _validate_gemini_response(json.dumps(response), context)

        self.assertEqual(
            set(gap["matched_skills"]),
            {"Data Warehousing", "ETL", "Informatica", "Oracle", "Python", "SQL"},
        )
        self.assertEqual(
            set(gap["missing_skills"]),
            {"Agile", "AWS", "Azure", "SQL Server"},
        )
        self.assertEqual(
            set(gap["additional_skills"]),
            {"Data Integration", "Data Pipelines"},
        )
        self.assertEqual(gap["match_percentage"], 60.0)
        self.assertEqual(
            [detail["skill"] for detail in validated["skill_details"]],
            gap["missing_skills"],
        )

    def test_roadmap_reason_allows_contextual_existing_skill_references(self) -> None:
        gap = analyze_skill_gap(ETL_SKILL_EXAMPLE, "ETL Developer")
        context = json.loads(
            build_analysis_summary(
                {
                    "recommendations": predict_careers(
                        ETL_SKILL_EXAMPLE,
                        limit=3,
                    ),
                    "skill_gaps": {"ETL Developer": gap},
                },
                "ETL Developer",
            )
        )
        response = json.loads(valid_gemini_response(gap["missing_skills"]))
        response["reason"] = (
            "Build on existing Python and SQL foundations while learning the "
            "listed skills for this career."
        )

        validated = _validate_gemini_response(json.dumps(response), context)

        self.assertIn("Python", validated["reason"])
        self.assertIn("SQL", validated["reason"])

    def test_recommending_existing_sql_is_rejected_and_logged(self) -> None:
        gap = analyze_skill_gap(ETL_SKILL_EXAMPLE, "ETL Developer")
        summary = build_analysis_summary(
            {
                "recommendations": predict_careers(
                    ETL_SKILL_EXAMPLE,
                    limit=3,
                ),
                "skill_gaps": {"ETL Developer": gap},
            },
            "ETL Developer",
        )
        invalid = json.loads(valid_gemini_response(gap["missing_skills"]))
        sql_server_detail = next(
            detail
            for detail in invalid["skill_details"]
            if detail["skill"] == "SQL Server"
        )
        sql_server_detail["what_to_practice"] = (
            "Practice SQL with a guided beginner exercise and review the result."
        )

        with patch("google.genai.Client") as client_class:
            client_class.return_value.interactions.create.return_value.output_text = (
                json.dumps(invalid)
            )
            with self.assertLogs("app.chatbot", level="WARNING") as captured_logs:
                response = generate_chat_response(
                    "Make me an ETL learning roadmap.",
                    summary,
                    "test-key",
                    "test-model",
                )

        self.assertEqual(
            client_class.return_value.interactions.create.call_count,
            2,
        )
        log_output = "\n".join(captured_logs.output)
        self.assertIn(
            "recommended existing skill 'SQL' in skill_details.what_to_practice",
            log_output,
        )
        self.assertNotIn("test-key", log_output)
        self.assertNotIn(ETL_SKILL_EXAMPLE, log_output)
        fallback = json.loads(response)
        self.assertEqual(fallback["response_type"], "roadmap")
        self.assertEqual(
            fallback["learning_priorities"],
            gap["missing_skills"],
        )

    def test_chatbot_uses_latest_resume_analysis_not_stale_session_state(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        app = AppTest.from_file(
            str(project_root / "app" / "app.py"),
            default_timeout=30,
        )
        app.session_state["page"] = "Resume Analyzer"
        app.session_state["analysis"] = {
            "recommendations": [{"career": "Business Analyst"}],
        }
        app.session_state["selected_career"] = "Business Analyst"
        app.session_state["chat_career"] = "Business Analyst"
        app.session_state["chat_history"] = [
            {"role": "assistant", "content": "Response to the old analysis."}
        ]
        captured: dict[str, object] = {}

        def capture_chat_request(
            question: str,
            summary: str,
            api_key: str,
            model: str,
            history: list[dict[str, str]],
        ) -> str:
            captured["summary"] = summary
            captured["history"] = history
            captured["question"] = question
            captured["api_key_provided"] = bool(api_key)
            captured["model"] = model
            missing_skills = json.loads(summary)["skills"]["missing_skills"]
            return json.dumps(
                {
                    "response_type": "roadmap",
                    "learning_priorities": missing_skills,
                    "reason": "This roadmap fits the selected career's requirements.",
                    "suggested_exercise": "Finish a small project and explain the result.",
                    "learning_order": missing_skills,
                    "skill_details": [
                        {
                            "skill": skill,
                            "why_learn": (
                                f"{skill} supports common responsibilities in this "
                                "career and builds useful job readiness."
                            ),
                            "what_to_practice": (
                                f"Practice {skill} using short exercises, then "
                                "review and improve each attempt."
                            ),
                            "practical_project": (
                                f"Build a beginner project focused on {skill} and "
                                "write a short summary of how it works."
                            ),
                        }
                        for skill in missing_skills
                    ],
                }
            )

        with patch.dict(
            os.environ,
            {
                "GEMINI_API_KEY": "test-key",
                "CAREERMATCH_DEBUG_SKILLS": "1",
            },
        ):
            with patch(
                "app.chatbot.generate_chat_response",
                side_effect=capture_chat_request,
            ):
                app.run()
                app.button(key="analyzer_load_sample").click().run()
                app.button(key="analyze_text").click().run()
                self.assertFalse(list(app.exception))
                self.assertEqual(app.session_state["chat_history"], [])
                self.assertNotIn("chat_career", app.session_state)

                app.session_state["page"] = "AI Career Assistant"
                app.run()
                selected_career = app.selectbox(key="chat_career").value
                self.assertEqual(
                    selected_career,
                    app.session_state["selected_career"],
                )
                app.checkbox[0].set_value(True)
                app.chat_input[0].set_value("What should I learn next?")
                app.run()

        self.assertFalse(list(app.exception))
        context = json.loads(str(captured["summary"]))
        current_analysis = app.session_state["analysis"]
        current_gap = current_analysis["skill_gaps"][selected_career]
        self.assertEqual(selected_career, "Java Developer")
        self.assertEqual(context["selected_career"], selected_career)
        self.assertEqual(len(current_gap["detected_skills"]), 8)
        self.assertEqual(current_gap["match_percentage"], 50.0)
        self.assertAlmostEqual(current_gap["jaccard_similarity"], 0.3846, places=4)
        self.assertEqual(
            context["career_recommendations"],
            [item["career"] for item in current_analysis["recommendations"]],
        )
        for field in (
            "detected_skills",
            "matched_skills",
            "missing_skills",
            "additional_skills",
        ):
            self.assertEqual(context["skills"][field], current_gap[field])
        self.assertEqual(
            context["skills"]["skill_match_percentage"],
            current_gap["match_percentage"],
        )
        self.assertEqual(captured["history"], [])
        self.assertEqual(captured["question"], "What should I learn next?")
        self.assertTrue(captured["api_key_provided"])
        self.assertEqual(captured["model"], "gemini-3.5-flash-lite")
        self.assertNotIn("Alex Morgan", str(captured["summary"]))
        rendered_markdown = "\n".join(
            str(element.value)
            for element in app.markdown
            if isinstance(element.value, str)
        )
        self.assertIn("Matched · already detected", rendered_markdown)
        self.assertIn("Missing · not detected in this profile", rendered_markdown)
        self.assertIn("chatbot-roadmap-card", rendered_markdown)
        self.assertIn("Practical project", rendered_markdown)
        self.assertIn("Development debug: structured context sent to Gemini", [
            element.label for element in app.expander
        ])

    def test_contradictory_gemini_response_is_retried_and_validated(self) -> None:
        gap = analyze_skill_gap(JAVA_SKILL_EXAMPLE, "Java Developer")
        summary = build_analysis_summary(
            {
                "recommendations": predict_careers(JAVA_SKILL_EXAMPLE, limit=3),
                "skill_gaps": {"Java Developer": gap},
            },
            "Java Developer",
        )
        invalid = json.loads(valid_gemini_response(gap["missing_skills"]))
        invalid["learning_priorities"][0] = "Java"
        invalid["learning_order"][0] = "Java"

        with patch("google.genai.Client") as client_class:
            interaction_client = client_class.return_value
            interaction_client.interactions.create.side_effect = [
                type("Interaction", (), {"output_text": json.dumps(invalid)})(),
                type(
                    "Interaction",
                    (),
                    {"output_text": valid_gemini_response(gap["missing_skills"])},
                )(),
            ]
            response = generate_chat_response(
                "Create a learning roadmap for me.",
                summary,
                "test-key",
                "test-model",
            )

        self.assertEqual(interaction_client.interactions.create.call_count, 2)
        roadmap = json.loads(response)
        self.assertIn("Agile", roadmap["learning_priorities"])
        self.assertNotIn("Java", roadmap["learning_priorities"])
        retry_input = interaction_client.interactions.create.call_args.kwargs["input"]
        self.assertIn("failed server-side validation", retry_input[-1]["content"][0]["text"])
        self.assertIn("outside Python missing_skills", retry_input[-1]["content"][0]["text"])

    def test_repeated_invalid_gemini_response_uses_python_fallback(self) -> None:
        gap = analyze_skill_gap(JAVA_SKILL_EXAMPLE, "Java Developer")
        summary = build_analysis_summary(
            {
                "recommendations": predict_careers(JAVA_SKILL_EXAMPLE, limit=3),
                "skill_gaps": {"Java Developer": gap},
            },
            "Java Developer",
        )
        invalid_response = json.dumps(
            {
                "learning_priorities": ["Java"],
                "reason": "This sequence builds capability for the selected career.",
                "suggested_exercise": "Complete a small end-to-end project.",
                "learning_order": ["Java"],
                "skill_details": [
                    {
                        "skill": "Java",
                        "why_learn": "Java supports common responsibilities in this career.",
                        "what_to_practice": "Practice Java with guided exercises and review results.",
                        "practical_project": "Build a small beginner project focused on Java.",
                    }
                ],
            }
        )

        with patch("google.genai.Client") as client_class:
            client_class.return_value.interactions.create.return_value.output_text = (
                invalid_response
            )
            response = generate_chat_response(
                "Create a learning roadmap for me.",
                summary,
                "test-key",
                "test-model",
            )

        self.assertEqual(
            client_class.return_value.interactions.create.call_count,
            2,
        )
        fallback = json.loads(response)
        self.assertEqual(fallback["response_type"], "roadmap")
        self.assertIn("Python fallback", fallback["reason"])
        self.assertEqual(
            fallback["learning_priorities"],
            gap["missing_skills"],
        )
        self.assertEqual(
            [detail["skill"] for detail in fallback["skill_details"]],
            gap["missing_skills"],
        )

    def test_invalid_json_is_retried_once(self) -> None:
        gap = analyze_skill_gap(JAVA_SKILL_EXAMPLE, "Java Developer")
        summary = build_analysis_summary(
            {
                "recommendations": predict_careers(JAVA_SKILL_EXAMPLE, limit=3),
                "skill_gaps": {"Java Developer": gap},
            },
            "Java Developer",
        )

        with patch("google.genai.Client") as client_class:
            interaction_client = client_class.return_value
            interaction_client.interactions.create.side_effect = [
                type("Interaction", (), {"output_text": "{invalid json"})(),
                type(
                    "Interaction",
                    (),
                    {"output_text": valid_gemini_response(gap["missing_skills"])},
                )(),
            ]
            response = generate_chat_response(
                "What should I learn?",
                summary,
                "test-key",
                "test-model",
            )

        self.assertEqual(interaction_client.interactions.create.call_count, 2)
        self.assertEqual(
            [detail["skill"] for detail in json.loads(response)["skill_details"]],
            gap["missing_skills"],
        )
        retry_input = interaction_client.interactions.create.call_args.kwargs["input"]
        self.assertIn("not valid JSON", retry_input[-1]["content"][0]["text"])

    def test_markdown_wrapped_json_is_accepted(self) -> None:
        gap = analyze_skill_gap(JAVA_SKILL_EXAMPLE, "Java Developer")
        summary = build_analysis_summary(
            {
                "recommendations": predict_careers(JAVA_SKILL_EXAMPLE, limit=3),
                "skill_gaps": {"Java Developer": gap},
            },
            "Java Developer",
        )
        fenced_response = f"```json\n{valid_gemini_response(gap['missing_skills'])}\n```"

        with patch("google.genai.Client") as client_class:
            interaction_client = client_class.return_value
            interaction_client.interactions.create.return_value.output_text = (
                fenced_response
            )
            response = generate_chat_response(
                "Make me a learning roadmap.",
                summary,
                "test-key",
                "test-model",
            )

        self.assertEqual(interaction_client.interactions.create.call_count, 1)
        roadmap = json.loads(response)
        self.assertEqual(
            [detail["skill"] for detail in roadmap["skill_details"]],
            gap["missing_skills"],
        )

    def test_missing_skill_detail_is_retried(self) -> None:
        gap = analyze_skill_gap(JAVA_SKILL_EXAMPLE, "Java Developer")
        summary = build_analysis_summary(
            {
                "recommendations": predict_careers(JAVA_SKILL_EXAMPLE, limit=3),
                "skill_gaps": {"Java Developer": gap},
            },
            "Java Developer",
        )
        incomplete = json.loads(valid_gemini_response(gap["missing_skills"]))
        incomplete["skill_details"].pop()

        with patch("google.genai.Client") as client_class:
            interaction_client = client_class.return_value
            interaction_client.interactions.create.side_effect = [
                type("Interaction", (), {"output_text": json.dumps(incomplete)})(),
                type(
                    "Interaction",
                    (),
                    {"output_text": valid_gemini_response(gap["missing_skills"])},
                )(),
            ]
            with self.assertLogs("app.chatbot", level="WARNING") as captured_logs:
                response = generate_chat_response(
                    "Make me a learning roadmap.",
                    summary,
                    "test-key",
                    "test-model",
                )

        self.assertEqual(interaction_client.interactions.create.call_count, 2)
        self.assertIn(
            "count did not match Python missing_skills",
            captured_logs.output[0],
        )
        self.assertEqual(
            len(json.loads(response)["skill_details"]),
            len(gap["missing_skills"]),
        )

    def test_additional_skill_cannot_be_a_learning_priority(self) -> None:
        gap = analyze_skill_gap(JAVA_SKILL_EXAMPLE, "Java Developer")
        summary = build_analysis_summary(
            {
                "recommendations": predict_careers(JAVA_SKILL_EXAMPLE, limit=3),
                "skill_gaps": {"Java Developer": gap},
            },
            "Java Developer",
        )
        invalid_response = json.dumps(
            {
                "response_type": "roadmap",
                "learning_priorities": gap["missing_skills"],
                "reason": "This sequence builds capability for the selected career.",
                "suggested_exercise": "Complete a small end-to-end project.",
                "learning_order": gap["missing_skills"],
                "skill_details": [
                    {
                        **json.loads(valid_gemini_response(gap["missing_skills"]))[
                            "skill_details"
                        ][0],
                        "skill": "Docker",
                    },
                    *json.loads(valid_gemini_response(gap["missing_skills"]))[
                        "skill_details"
                    ][1:],
                ],
            }
        )

        with patch("google.genai.Client") as client_class:
            interaction_client = client_class.return_value
            interaction_client.interactions.create.return_value.output_text = (
                invalid_response
            )
            with self.assertLogs("app.chatbot", level="WARNING") as captured_logs:
                response = generate_chat_response(
                    "What should I learn?",
                    summary,
                    "test-key",
                    "test-model",
                )

        self.assertEqual(interaction_client.interactions.create.call_count, 2)
        self.assertIn(
            "outside Python missing_skills in skill_details",
            captured_logs.output[0],
        )
        fallback = json.loads(response)
        self.assertEqual(fallback["response_type"], "conversation")
        self.assertIn(
            "Additional skills: Docker, Hibernate, REST API",
            fallback["answer"],
        )

    def test_skill_details_cover_each_missing_skill_once(self) -> None:
        gap = analyze_skill_gap(JAVA_SKILL_EXAMPLE, "Java Developer")
        summary = build_analysis_summary(
            {
                "recommendations": predict_careers(JAVA_SKILL_EXAMPLE, limit=3),
                "skill_gaps": {"Java Developer": gap},
            },
            "Java Developer",
        )
        invalid = json.loads(valid_gemini_response(gap["missing_skills"]))
        invalid["skill_details"][-1] = invalid["skill_details"][0]

        with patch("google.genai.Client") as client_class:
            interaction_client = client_class.return_value
            interaction_client.interactions.create.side_effect = [
                type("Interaction", (), {"output_text": json.dumps(invalid)})(),
                type(
                    "Interaction",
                    (),
                    {"output_text": valid_gemini_response(gap["missing_skills"])},
                )(),
            ]
            with self.assertLogs("app.chatbot", level="WARNING") as captured_logs:
                response = generate_chat_response(
                    "Make me a learning roadmap.",
                    summary,
                    "test-key",
                    "test-model",
                )

        self.assertEqual(interaction_client.interactions.create.call_count, 2)
        self.assertIn("duplicate skill details", captured_logs.output[0])
        roadmap = json.loads(response)
        self.assertEqual(
            [detail["skill"] for detail in roadmap["skill_details"]],
            gap["missing_skills"],
        )

    def test_gemini_errors_do_not_expose_api_key(self) -> None:
        gap = analyze_skill_gap(JAVA_SKILL_EXAMPLE, "Java Developer")
        summary = build_analysis_summary(
            {
                "recommendations": predict_careers(JAVA_SKILL_EXAMPLE, limit=3),
                "skill_gaps": {"Java Developer": gap},
            },
            "Java Developer",
        )
        with patch("google.genai.Client") as client_class:
            client_class.return_value.interactions.create.side_effect = Exception(
                "request failed with test-key"
            )
            with self.assertRaisesRegex(RuntimeError, "Gemini request failed") as error:
                generate_chat_response(
                    "Question",
                    summary,
                    "test-key",
                    "test-model",
                )

        self.assertNotIn("test-key", str(error.exception))

    def test_required_artifacts_exist(self) -> None:
        self.assertTrue(load_skill_dictionary())
        self.assertTrue(load_career_profiles())

    def test_saved_confusion_matrix_matches_held_out_metrics(self) -> None:
        models_dir = Path(__file__).resolve().parents[1] / "models"
        with (models_dir / "model_metadata.json").open(encoding="utf-8") as file:
            metadata = json.load(file)
        with (models_dir / "final_model_confusion_matrix.csv").open(
            newline="", encoding="utf-8"
        ) as file:
            matrix_rows = list(csv.DictReader(file))
        with (models_dir / "final_model_evaluation.csv").open(
            newline="", encoding="utf-8"
        ) as file:
            svm_result = next(
                row for row in csv.DictReader(file) if row["Model"] == "SVM"
            )

        categories = metadata["categories"]
        self.assertEqual([row["Actual Career"] for row in matrix_rows], categories)
        self.assertEqual(
            [column for column in matrix_rows[0] if column != "Actual Career"],
            categories,
        )
        total = sum(int(row[category]) for row in matrix_rows for category in categories)
        correct = sum(
            int(row[category])
            for row, category in zip(matrix_rows, categories)
        )
        self.assertEqual(total, metadata["testing_records"])
        self.assertAlmostEqual(
            correct / total, float(svm_result["Accuracy"]), places=12
        )

    def test_missing_backend_artifact_is_explicit(self) -> None:
        career_engine.load_career_model.clear()
        with patch.object(career_engine, "MODEL_PATH", Path("missing-model.joblib")):
            with self.assertRaisesRegex(FileNotFoundError, "Career model not found"):
                career_engine.load_career_model()
        career_engine.load_career_model.clear()


if __name__ == "__main__":
    unittest.main()
