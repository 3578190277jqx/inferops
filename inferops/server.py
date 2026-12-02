import argparse
from functools import partial
from pathlib import Path

from fastapi import FastAPI
import uvicorn

from inferops.api import create_app
from inferops.evidence_qa import judge_with_ollama, limit_evidence_judge
from inferops.evidence_sessions import EvidenceSessions
from inferops.index import Index
from inferops.monitoring import check_ollama_readiness
from inferops.ollama import Ollama, OllamaEmbedding
from inferops.workflow import Diagnose


PROJECT = Path(__file__).resolve().parents[1]
EMBEDDING_MODEL = "bge-m3:latest"
ANSWER_MODEL = "qwen2.5:7b"


def build_local_app(
    server: Ollama, data_dir: Path, *, model: str = ANSWER_MODEL, model_concurrency: int = 2,
) -> FastAPI:
    index = Index(data_dir / "index.sqlite", OllamaEmbedding(server, EMBEDDING_MODEL))
    index.rebuild(PROJECT / "runbooks")
    diagnose = Diagnose(data_dir / "checkpoints.sqlite", index, generate=None)
    sessions = EvidenceSessions(
        data_dir / "evidence.sqlite",
        lambda query, document: index.search(query, document=document),
        limit_evidence_judge(
            partial(judge_with_ollama, server, model), max_concurrent=model_concurrency,
        ),
    )
    return create_app(
        diagnose,
        evidence_sessions=sessions,
        readiness=partial(check_ollama_readiness, server, embedding_model=EMBEDDING_MODEL, answer_model=model),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the local InferOps HTTP service")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default=ANSWER_MODEL)
    parser.add_argument("--model-concurrency", type=int, default=2, help="max concurrent evidence model calls")
    parser.add_argument("--data-dir", type=Path, default=PROJECT / ".inferops" / "http")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.model_concurrency < 1:
        parser.error("--model-concurrency must be positive")

    with Ollama(args.ollama_url) as server:
        app = build_local_app(server, args.data_dir, model=args.model, model_concurrency=args.model_concurrency)
        uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
