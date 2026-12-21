import argparse
import os
import re
import sys
from typing import List

from sqlalchemy.orm import Session

from analysis.handlers import rewrite_query_with_history
from config.manager import get_config
from core.constants import REFERENTIAL_PATTERN
from core.types import UserRequest
from database.engine import Base, SessionLocal, engine
from database.models import ChatSession, User
from embedding.models import load
from graph.builder import run_agent
from llm.client import HF_LLM, initialize_hf_llm
from repositories.message import create_message, get_recent_messages
from repositories.message import create_session


def need_history_context(query: str, history_exists: bool) -> bool:
    if not history_exists:
        return False
    return len(query.strip().split()) <= 8 and bool(
        re.search(pattern=REFERENTIAL_PATTERN, string=query, flags=re.IGNORECASE)
    )


def load_recent_history(db: Session, session_id: str, limit: int = 8) -> List:
    return get_recent_messages(db, session_id, limit)


def save_message(db: Session, session_id: str, role: str, content: str):
    create_message(db, session_id, role, content)


def chat(
    db: Session,
    user_id: str,
    session_id: str,
    query: str,
    documents=None,
    images=None,
    audio=None,
) -> str:
    history = load_recent_history(db, session_id)
    save_message(db, session_id, role="User", content=query)

    effective_query = query
    if need_history_context(query, len(history) > 0):
        context = "\n\n".join(f"{m.role}: {m.content}" for m in history)
        effective_query = rewrite_query_with_history(query, context)

    request = UserRequest(
        query=effective_query,
        documents=documents or [],
        images=images or [],
        audio=audio or [],
    )

    result = run_agent(request, user_id=user_id, session_id=session_id, db=db)

    answer = result if isinstance(result, str) else str(result)
    save_message(db, session_id, role="Assistant", content=answer)
    return answer


def _direct_session(db: Session, user_id: str | None, session_id: str | None):
    if user_id:
        user = db.get(User, user_id)
        if user is None:
            raise ValueError(f"Unknown user ID: {user_id}")
    else:
        user = db.query(User).first()
        if user is None:
            user = User(username="direct-chat", hashed_password="")
            db.add(user)
            db.commit()
            db.refresh(user)

    if session_id:
        chat_session = db.get(ChatSession, session_id)
        if chat_session is None:
            raise ValueError(f"Unknown session ID: {session_id}")
        if chat_session.user_id != user.id:
            raise ValueError("Session ID does not belong to the selected user")
    else:
        chat_session = create_session(db, user.id)

    return user, chat_session


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Agentic RAG directly")
    parser.add_argument("query", nargs="?", help="One-shot query")
    parser.add_argument("--user-id")
    parser.add_argument("--session-id")
    parser.add_argument("--document", action="append", default=[], help="Document path")
    args = parser.parse_args(argv)

    os.environ.setdefault("LLM_SERVER_URL", "https://openrouter.ai/api/v1")
    initialize_hf_llm()
    if not HF_LLM.api_key:
        print("OPEN_ROUTER_API_KEY is not set.", file=sys.stderr)
        return 2

    Base.metadata.create_all(engine)
    load(get_config().vector_db_path)
    db = SessionLocal()
    try:
        user, chat_session = _direct_session(db, args.user_id, args.session_id)
        print(f"User: {user.id}")
        print(f"Session: {chat_session.id}")

        def ask(query: str) -> None:
            print(chat(db, user.id, chat_session.id, query, documents=args.document))

        if args.query:
            ask(args.query)
            return 0

        print("Enter queries (Ctrl-D or an empty line to exit).")
        while True:
            try:
                query = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not query:
                break
            ask(query)
        return 0
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
