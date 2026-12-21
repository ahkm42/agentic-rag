import unittest

import conftest  # noqa: F401

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from core.types import ActiveContext, SessionContext, UserRequest
from database.models import Base, UserDocument
from resolve.resolver import resolve


class TestPersistentDocumentScope(unittest.TestCase):
    def setUp(self):
        engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
        )
        Base.metadata.create_all(bind=engine)
        self.db = sessionmaker(bind=engine)()

    def tearDown(self):
        self.db.close()

    def add_document(self, user_id, doc_id, kind="document"):
        self.db.add(
            UserDocument(
                user_id=user_id,
                doc_id=doc_id,
                filename=doc_id,
                kind=kind,
            )
        )
        self.db.commit()

    def test_fresh_session_includes_owners_documents(self):
        self.add_document("user-a", "user-a:policy.docx")
        self.add_document("user-a", "user-a:notes.docx")
        self.add_document("user-b", "user-b:private.docx")

        targets = resolve(
            UserRequest(query="When is the release?"),
            ActiveContext(),
            SessionContext(),
            "user-a",
            self.db,
        )

        self.assertEqual(
            set(targets.documents),
            {"user-a:policy.docx", "user-a:notes.docx"},
        )

    def test_duplicate_document_ids_are_removed(self):
        self.db.add_all(
            [
                UserDocument(
                    user_id="user-a",
                    doc_id="user-a:policy.docx",
                    filename="policy.docx",
                    kind="document",
                ),
                UserDocument(
                    user_id="user-a",
                    doc_id="user-a:policy.docx",
                    filename="policy.docx",
                    kind="document",
                ),
            ]
        )
        self.db.commit()

        targets = resolve(
            UserRequest(query="What does the policy say?"),
            ActiveContext(),
            SessionContext(),
            "user-a",
            self.db,
        )

        self.assertEqual(targets.documents, ["user-a:policy.docx"])

    def test_herb_documents_retain_cross_session_behavior(self):
        self.add_document("user-a", "user-a:product.json", kind="herb")
        self.add_document("user-b", "user-b:product.json", kind="herb")

        owner_targets = resolve(
            UserRequest(query="When is launch?"),
            ActiveContext(),
            SessionContext(),
            "user-a",
            self.db,
        )
        other_targets = resolve(
            UserRequest(query="When is launch?"),
            ActiveContext(),
            SessionContext(),
            "user-b",
            self.db,
        )

        self.assertEqual(owner_targets.documents, ["user-a:product.json"])
        self.assertEqual(other_targets.documents, ["user-b:product.json"])

    def test_active_and_session_scopes_retain_existing_behavior(self):
        self.add_document("user-a", "user-a:persisted.docx")

        active_targets = resolve(
            UserRequest(query="Summarize this"),
            ActiveContext(active_documents={"user-a:active.docx"}),
            SessionContext(),
            "user-a",
            self.db,
        )
        session_targets = resolve(
            UserRequest(query="Summarize this"),
            ActiveContext(),
            SessionContext(session_documents={"user-a:session.docx"}),
            "user-a",
            self.db,
        )

        self.assertEqual(active_targets.documents, ["user-a:active.docx"])
        self.assertEqual(session_targets.documents, ["user-a:session.docx"])


if __name__ == "__main__":
    unittest.main()
