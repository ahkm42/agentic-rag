import json
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.manager import get_config
from core.types import BaseMeta, Chunk


SOURCE_TYPES = (
    "team", "customers", "slack", "documents", "meeting_transcripts",
    "meeting_chats", "urls", "prs",
)
IGNORED_FIELDS = {
    "answerable_questions", "unanswerable_questions", "image", "images",
    "audio", "video", "image_data", "audio_data", "video_data", "embedding",
    "embeddings", "base64", "attachments",
}
ID_FIELDS = (
    "artifact_id", "id", "document_id", "message_id", "thread_id", "url", "file_id",
)
TEXT_FIELDS = {
    "text", "content", "body", "message", "messages", "title", "name",
    "description", "summary", "transcript", "subject", "comments", "content_text",
}


def _text_lines(value, prefix=""):
    if isinstance(value, str):
        if value.strip():
            yield f"{prefix}: {value.strip()}" if prefix else value.strip()
    elif isinstance(value, list):
        for item in value:
            yield from _text_lines(item, prefix)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key.lower() not in IGNORED_FIELDS:
                yield from _text_lines(item, f"{prefix}.{key}" if prefix else key)


def _records(value, path):
    if isinstance(value, list):
        for index, item in enumerate(value):
            yield from _records(item, f"{path}/{index}")
    elif isinstance(value, dict):
        if any(key in value for key in (*ID_FIELDS, *TEXT_FIELDS)):
            artifact_id = next(
                (str(value[key]) for key in ID_FIELDS
                 if isinstance(value.get(key), (str, int)) and str(value[key])),
                path,
            )
            yield artifact_id, value
        else:
            for key, item in value.items():
                if key.lower() not in IGNORED_FIELDS:
                    yield from _records(item, f"{path}/{key}")
    elif isinstance(value, str) and value.strip():
        yield path, value


def process_herb_json(file_path):
    path = Path(file_path)
    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict) or not any(key in data for key in SOURCE_TYPES):
        raise ValueError("Expected a HERB product JSON with supported source fields")

    product_id = str(data.get("product_id") or path.stem)
    meta = BaseMeta(doc_id=path.name, title=product_id, source_type="herb")
    cfg = get_config().chunking
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.max_tokens, chunk_overlap=cfg.overlap_tokens
    )
    chunks = []
    for source_type in SOURCE_TYPES:
        for artifact_id, record in _records(data.get(source_type), source_type):
            text = "\n".join(_text_lines(record))
            for part in splitter.split_text(text):
                chunk_text = f"Product: {product_id}\nSource: {source_type}\n{part}"
                chunks.append(
                    Chunk(
                        text=chunk_text,
                        doc_id=meta.doc_id,
                        chunk_index=len(chunks),
                        chunk_type="text",
                        section_path=[product_id, source_type, artifact_id],
                        token_count=len(chunk_text.split()),
                        product_id=product_id,
                        source_type=source_type,
                        artifact_id=artifact_id,
                    )
                )
    if not chunks:
        raise ValueError("HERB product JSON contains no supported text records")
    return chunks, meta, {}, {}
