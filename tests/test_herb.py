import ast
import json
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import conftest  # noqa: F401


class TestHerbKnowledgeBase(unittest.TestCase):
    def test_new_session_resolves_only_owners_herb(self):
        from core.types import ActiveContext, ResolvedTargets, SessionContext, UserRequest

        path = Path(__file__).resolve().parents[1] / "resolve/resolver.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in {"resolve_targets", "resolve"}]
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *functions], type_ignores=[])
        namespace = {
            "ResolvedTargets": ResolvedTargets,
            "extract_document_mentions": lambda *args: [],
            "contains_signal": lambda *args: False,
            "ALL_FILES_SIGNALS": set(),
            "user_doc_ids": lambda user_id, db: ["user-a:product.json"] if user_id == "user-a" else [],
            "user_herb_doc_ids": lambda user_id, db: ["user-a:product.json"] if user_id == "user-a" else [],
            "llm_reference_resolver": lambda *args: ResolvedTargets(documents=["user-a:product.json"]),
        }
        exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
        request = UserRequest(query="When is launch?")
        owner = namespace["resolve"](request, ActiveContext(), SessionContext(), "user-a", None)
        other = namespace["resolve"](request, ActiveContext(), SessionContext(), "user-b", None)
        self.assertEqual(owner.documents, ["user-a:product.json"])
        self.assertEqual(other.documents, [])

    def test_nested_records_exclude_questions_and_nontext(self):
        class Splitter:
            def __init__(self, **kwargs):
                pass

            def split_text(self, text):
                return [text] if text else []

        splitters = types.ModuleType("langchain_text_splitters")
        splitters.RecursiveCharacterTextSplitter = Splitter
        manager = types.ModuleType("config.manager")
        manager.get_config = lambda: types.SimpleNamespace(
            chunking=types.SimpleNamespace(max_tokens=500, overlap_tokens=60)
        )
        with patch.dict(sys.modules, {"langchain_text_splitters": splitters, "config.manager": manager}):
            spec = importlib.util.spec_from_file_location("herb_test_handler", Path(__file__).resolve().parents[1] / "ingest/handlers/herb_handler.py")
            handler = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(handler)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "Product.json"
            path.write_text(json.dumps({
                "slack": [{"id": "thread-1", "messages": [{"text": "Launch Friday", "image": "hidden"}], "answerable_questions": ["hidden question"]}],
                "documents": {"doc-2": {"content": "Launch plan"}},
                "answerable_questions": ["excluded"],
                "unanswerable_questions": ["excluded too"],
            }), encoding="utf-8")
            chunks, meta, images, tables = handler.process_herb_json(path)

        self.assertEqual(meta.source_type, "herb")
        self.assertEqual([(c.product_id, c.source_type, c.artifact_id) for c in chunks], [
            ("Product", "slack", "thread-1"),
            ("Product", "documents", "documents/doc-2"),
        ])
        self.assertIn("Launch Friday", chunks[0].text)
        self.assertNotIn("hidden", " ".join(chunk.text for chunk in chunks))
        self.assertNotIn("excluded", " ".join(chunk.text for chunk in chunks))
        self.assertEqual((images, tables), ({}, {}))

    def test_upload_reload_and_new_session_scope(self):
        import numpy as np
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        from core.types import ActiveContext, Data, Intent, ResolvedTargets, SessionContext, UserRequest
        from database.models import Base
        from embedding.models import VectorStore, load
        from orchestrator.handlers import handle_document, handle_uploads
        from repositories.document import list_user_documents
        from resolve.resolver import resolve
        from retriever.query_expansion import build_context
        from retriever.search import search_text

        data_fields = ("docs", "chunks", "chunk_by_key", "chunk_keys", "doc_to_chunks", "image_to_chunks", "table_to_chunks")
        vector_fields = ("text_index", "text_meta", "doc_image_index", "doc_image_meta", "image_index", "image_meta", "indexed_images", "indexed_chunks", "indexed_doc_images", "indexed_docs")
        originals = [(obj, field, getattr(obj, field)) for obj, fields in ((Data, data_fields), (VectorStore, vector_fields)) for field in fields]

        def reset():
            for obj, field, value in originals:
                if field.endswith("_index"):
                    setattr(obj, field, None)
                else:
                    setattr(obj, field, type(value)())

        reset()
        self.addCleanup(lambda: [setattr(obj, field, value) for obj, field, value in originals])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "AnomalyForce.json"
            path.write_text(json.dumps({
                "product_id": "AnomalyForce",
                "slack": [{"id": "thread-1", "messages": [{"text": "The launch is on Friday."}]}],
                "documents": [{"id": "doc-1", "content": "The launch plan is ready.", "image": "ignore-image"}],
                "answerable_questions": [{"question": "ignore-question", "answer": "ignore-answer"}],
                "unanswerable_questions": ["ignore-unanswerable"],
            }), encoding="utf-8")
            engine = create_engine("sqlite:///:memory:")
            Base.metadata.create_all(engine)
            db = sessionmaker(bind=engine)()
            self.addCleanup(db.close)

            def embed(texts, is_query=False):
                return np.array([[1.0, 0.0] for _ in texts], dtype="float32")

            request = UserRequest(query="When is the launch?", documents=[str(path)])
            with patch("orchestrator.handlers.PERSIST_DIR", directory), patch("embedding.indexer.embed_text", side_effect=embed):
                handle_uploads(request, ActiveContext(has_file=True), "session-1", "user-a", db)
                count = VectorStore.text_index.ntotal
                handle_uploads(request, ActiveContext(has_file=True), "session-1", "user-a", db)
                self.assertEqual(VectorStore.text_index.ntotal, count)

            self.assertEqual(list_user_documents(db, "user-a")[0].kind, "herb")
            self.assertEqual(list_user_documents(db, "user-b"), [])
            self.assertNotIn("ignore-question", " ".join(chunk.text for chunk in Data.chunks))
            self.assertNotIn("ignore-image", " ".join(chunk.text for chunk in Data.chunks))

            reset()
            load(directory)
            self.assertEqual(VectorStore.text_index.ntotal, count)
            with patch("resolve.resolver.llm_reference_resolver", return_value=ResolvedTargets(documents=["user-a:AnomalyForce.json"])) as llm_resolver:
                targets = resolve(UserRequest(query="When is the launch?"), ActiveContext(), SessionContext(), "user-a", db)
                other = resolve(UserRequest(query="When is the launch?"), ActiveContext(), SessionContext(), "user-b", db)
                self.assertEqual(targets.documents, ["user-a:AnomalyForce.json"])
                self.assertEqual(other.documents, [])
                llm_resolver.assert_called_once()

            with patch("retriever.search.embed_text", side_effect=embed):
                hits = search_text("launch", allowed_doc_ids=targets.documents)
                self.assertEqual(search_text("launch", allowed_doc_ids=[]), [])
            self.assertTrue(any(hit["artifact_id"] == "thread-1" and hit["source_type"] == "slack" and hit["product_id"] == "AnomalyForce" for hit in hits))
            context = build_context(hits, [])
            self.assertIn("AnomalyForce > slack > thread-1", context)
            self.assertIn("The launch is on Friday", context)
            def rerank(query, chunks, **kwargs):
                return [dict(chunk, score=1.0) for chunk in chunks]

            with patch("retriever.search.embed_text", side_effect=embed), patch("retriever.search.rerank", side_effect=rerank), patch("retriever.search.retrieval_chunk_image", return_value=[]), patch("orchestrator.handlers.final_rag_llm", return_value="Friday") as final_llm:
                answer = handle_document(Intent.DOCUMENT_QA, UserRequest(query="When is the launch?"), targets, k=5)
            self.assertEqual(answer, "Friday")
            self.assertIn("The launch is on Friday", final_llm.call_args.args[1])


if __name__ == "__main__":
    unittest.main()
