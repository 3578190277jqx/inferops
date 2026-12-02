import argparse
from collections import Counter
import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from inferops.evidence_qa import (
    ConfirmedRateLimitSource,
    EvidenceAnswer,
    EvidenceConversation,
    answer_from_candidates,
    judge_with_ollama,
)
from inferops.index import Index
from inferops.ollama import Ollama, OllamaEmbedding, ProviderError


def print_answer(result: EvidenceAnswer) -> None:
    print(f"   候选 {len(result.candidate_ids)} | {result.status} ({result.reason})", flush=True)
    print(f"   {result.answer}", flush=True)
    if result.citations:
        print(f"   引用 {', '.join(result.citations)}", flush=True)


def run_interactive(conversation: EvidenceConversation) -> int:
    choices: dict[str, ConfirmedRateLimitSource] = {"1": "upstream-429", "2": "gateway-429"}
    print("InferOps 证据问答。输入 /exit 退出。", flush=True)
    while True:
        pending = conversation.awaiting_clarification
        prompt = "来源 [1 供应商返回 / 2 网关转发前拦截]> " if pending else "问题> "
        try:
            text = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if text == "/exit":
            return 0
        if not text:
            continue
        try:
            if pending:
                source = choices.get(text)
                if source is None:
                    print("请用 1 或 2 确认来源。", flush=True)
                    continue
                result = conversation.confirm_source(source)
            else:
                result = conversation.ask(text)
        except ProviderError as exc:
            print(f"检索暂不可用（{exc.code}），可以重试。", flush=True)
            continue
        print_answer(result)


def main() -> int:
    parser = argparse.ArgumentParser(description="评测 RAG 的证据判断")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="qwen2.5:7b")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--question", help="单条问题")
    mode.add_argument("--interactive", action="store_true", help="在终端提问并补充 429 来源")
    args = parser.parse_args()
    if args.question is not None and not args.question.strip():
        parser.error("--question 不能为空")
    project = Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix="inferops-evidence-") as scratch, Ollama(args.ollama_url) as server:
        index = Index(Path(scratch) / "index.sqlite", OllamaEmbedding(server, "bge-m3:latest"))
        index.rebuild(project / "runbooks")
        judge = partial(judge_with_ollama, server, args.model)
        if args.interactive:
            conversation = EvidenceConversation(
                lambda query, source: index.search(query, document=source), judge,
            )
            return run_interactive(conversation)
        if args.question:
            print_answer(answer_from_candidates(args.question, index.search(args.question), judge))
            return 0

        labels = (project / "examples" / "evidence_qa_eval.jsonl").read_text(encoding="utf-8-sig")
        cases = [json.loads(line) for line in labels.splitlines() if line.strip()]
        candidate_sets = [index.search(case["query"], limit=5) for case in cases]
        totals = Counter(case["status"] for case in cases)
        passed: Counter[str] = Counter()
        for i, (case, candidates) in enumerate(zip(cases, candidate_sets, strict=True), 1):
            result = answer_from_candidates(case["query"], candidates, judge)
            documents = {chunk.document for chunk in candidates if chunk.citation_id in result.citations}
            expected = case["status"]
            ok = result.status == expected and documents == set(case["documents"])
            if expected == "answered":
                ok = ok and case.get("evidence_text", "") in result.answer
            elif expected == "needs_clarification":
                ok = ok and not result.citations and "是否已转发" in result.answer
            else:
                ok = ok and not result.citations and result.reason in {"no_candidates", "not_supported"}
            passed[expected] += int(ok)
            print(f"{i}. {'通过' if ok else '检查'} | {case['query']}", flush=True)
            print_answer(result)
    for status, label in (
        ("answered", "可答问题带正确证据"),
        ("needs_clarification", "来源不明问题正确追问"),
        ("insufficient_evidence", "无答案问题正确拒答"),
    ):
        print(f"{label} {passed[status]}/{totals[status]}")
    return 0 if cases and passed.total() == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
