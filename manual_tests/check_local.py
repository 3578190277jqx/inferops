import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from inferops.incident import Incident
from inferops.index import Index, IndexError
from inferops.ollama import Ollama, OllamaEmbedding, ProviderError
from inferops.workflow import Diagnose, case_queries


PROJECT = Path(__file__).resolve().parents[1]
RUNBOOKS = PROJECT / "runbooks"


def check_retrieval(index: Index) -> None:
    cases = [
        (case_queries["queue_delay"], "queue-delay", 1),
        (case_queries["upstream_rate_limited"], "upstream-429", 1),
        ("入口排队很久才看到模型开始输出，应先查哪里？", "queue-delay", 1),
        # The gateway runbook also uses these exact terms when it links to the upstream guide.
        ("请求被模型上游限流，收到状态 429，要怎么处理？", "upstream-429", 2),
    ]
    failures = []
    for mode in ("lexical", "dense", "hybrid"):
        matches = 0
        for number, (query, expected, lexical_limit) in enumerate(cases, 1):
            limit = lexical_limit if mode == "lexical" else 1
            hits = index.search(query, mode=mode, limit=limit)
            if any(hit.document == expected for hit in hits):
                matches += 1
            else:
                actual = ", ".join(dict.fromkeys(hit.document for hit in hits)) or "无结果"
                failures.append(f"{mode} 第 {number} 条预期前 {limit} 名有 {expected}，实际 {actual}")
        print(f"{mode}: {matches}/{len(cases)}")
    limits_query = "请求已经转发到模型供应商，供应商响应 HTTP 429。要核对哪些限额？"
    hits = index.search(limits_query, limit=5)
    rank = next(
        (position for position, hit in enumerate(hits, 1) if hit.document == "upstream-429"
         and "检查账户额度、单位时间的请求数和并发请求数。" in hit.text),
        None,
    )
    if rank is None:
        failures.append("混合检索前 5 名缺少上游 429 手册的限额排查段落")
    else:
        print(f"上游 429 限额段落名次 {rank}")
    if failures:
        raise ValueError("\n".join(failures))


def check_incident(index: Index, checkpoints: Path) -> None:
    fixture = PROJECT / "examples" / "upstream-429.json"
    incident = Incident.model_validate_json(fixture.read_text(encoding="utf-8-sig"))
    graph = Diagnose(checkpoints, index, generate=None)
    result = graph.run(incident)
    replay_matches = graph.replay(result["run_id"]) == result
    action = next(
        (ref for ref in result["references"] if ref["document"] == "upstream-429"
         and "Retry-After" in ref["text"] and "限制重试次数" in ref["text"]),
        None,
    )
    print("原因", result["finding"]["cause"])
    print("摘要", result["summary"])
    print("引用", ", ".join(result["citations"]))
    print("回放一致", replay_matches)
    if result["finding"]["cause"] != "upstream_rate_limited" or "OBS-1" not in result["citations"]:
        raise ValueError("未得到预期的 429 判断和 OBS-1 证据")
    if result["retrieval_mode"] != "hybrid" or action is None:
        raise ValueError("未通过混合检索引用 Retry-After 处理步骤")
    if not replay_matches:
        raise ValueError("SQLite 回放与首次诊断不一致")


def main() -> int:
    parser = argparse.ArgumentParser(description="InferOps local interview tests")
    parser.add_argument("--mode", choices=("retrieval", "incident", "all"), default="incident")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11438")
    args = parser.parse_args()
    try:
        with TemporaryDirectory(prefix="inferops-test-") as scratch, Ollama(args.ollama_url) as ollama:
            state = Path(scratch)
            index = Index(state / "index.sqlite", OllamaEmbedding(ollama, "bge-m3:latest"))
            meta = index.rebuild(RUNBOOKS)
            print(f"已索引 {meta['documents']} 份手册、{meta['chunks']} 个片段")
            if args.mode in ("retrieval", "all"):
                check_retrieval(index)
            if args.mode in ("incident", "all"):
                check_incident(index, state / "checkpoints.sqlite")
    except ProviderError as exc:
        print(f"无法使用本地 Ollama（{exc.code}）。请检查启动窗口和 bge-m3:latest。", file=sys.stderr)
        return 1
    except (IndexError, OSError, ValueError) as exc:
        print(f"测试失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
