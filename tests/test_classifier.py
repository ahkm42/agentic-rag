import unittest

import conftest  # noqa: F401

from core.types import Intent, QueryContext
from router.classifier import classify_query


class TestDocumentClassification(unittest.TestCase):
    def setUp(self):
        self.context = QueryContext(has_stored_documents=True, num_documents=2)

    def test_clear_general_conversation_remains_general_with_documents(self):
        queries = (
            "Hello",
            "How are you?",
            "Thanks",
            "Tell me a joke",
            "What is the weather?",
        )
        for query in queries:
            with self.subTest(query=query):
                self.assertEqual(
                    classify_query(query, self.context),
                    Intent.GENERAL_CHAT,
                )

    def test_factual_document_question_remains_document_qa(self):
        self.assertEqual(
            classify_query(
                "What database version does the Phoenix project use?",
                self.context,
            ),
            Intent.DOCUMENT_QA,
        )

    def test_factual_artifact_questions_use_document_qa(self):
        questions = (
            "According to the summary of shAIX pull request 1, why is its training dataset being expanded with complex query patterns?",
            "According to the summary of the Slack message, what difficulty did users report?",
            "What does the document summary say about API health?",
            "Why does this artifact describe the change?",
            "What happened in PR 1?",
        )
        for question in questions:
            with self.subTest(question=question):
                self.assertEqual(classify_query(question, self.context), Intent.DOCUMENT_QA)

    def test_explicit_summary_requests_remain_summaries(self):
        requests = (
            "Summarize the document",
            "Give me a summary of the document",
            "What is the summary of the document?",
            "How would you summarize the PR?",
        )
        for request in requests:
            with self.subTest(request=request):
                self.assertEqual(classify_query(request, self.context), Intent.DOCUMENT_SUMMARIZE)

    def test_section_summary_remains_section_summary(self):
        self.assertEqual(
            classify_query("Summarize the introduction section of the document", self.context),
            Intent.DOCUMENT_SECTION_SUMMARIZE,
        )
