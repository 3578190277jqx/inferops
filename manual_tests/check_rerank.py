import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from inferops.index import Index
from inferops.ollama import Ollama, OllamaEmbedding
from inferops.rerank import first_document_rank, rerank, summarize_ranks


def print_metrics(label: str, ranks: list[int | None], top_k: int) -> None:
    row = summarize_ranks(ranks)
    count = row["samples"]
    print(
        f"{label}  Top-1 {row['top1']}/{count} | "
        f"Recall@{top_k} {row['hits']}/{count} | "
        f"MRR@{top_k} {row['mrr']:.3f}"
    )

def main() -> None:
    parser = argparse.ArgumentParser(description="在同一批混合检索候选上比较重排前后的名次")
    parser.add_argument("--model", required=True, help="E 盘上的本地 Cross-Encoder 模型目录")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--case", type=int, help="只跑指定样本编号，默认跑全部")
    parser.add_argument("--evidence-only", action="store_true", help="只跑标注了答案段落的题")
    parser.add_argument("--top-k", type=int, choices=(3, 5), default=5)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    model_dir = Path(args.model).resolve()
    if not (model_dir / "model.safetensors").is_file():
        parser.error(f"本地模型目录缺少 model.safetensors：{model_dir}")
    labels = (project / "examples" / "rerank_eval.jsonl").read_text(encoding="utf-8-sig")
    cases = list(enumerate((json.loads(line) for line in labels.splitlines() if line.strip()), 1))
    if args.case is not None:
        cases = [case for case in cases if case[0] == args.case]
    if args.evidence_only:
        cases = [case for case in cases if case[1].get("evidence_text")]
    if not cases:
        parser.error("找不到指定的评测用例")

    try:
        from sentence_transformers import CrossEncoder
        import torch
    except ImportError as exc:
        parser.error(f"请使用独立重排环境运行：{exc}")

    torch.set_num_threads(4)
    started = perf_counter()
    model = CrossEncoder(
        str(model_dir), device="cpu", max_length=512, local_files_only=True,
        model_kwargs={"dtype": torch.bfloat16},
    )
    print(f"重排模型 {model_dir.name} | CPU BF16，4 线程 | 加载 {perf_counter() - started:.2f} 秒", flush=True)

    def score_pairs(pairs):
        return model.predict(pairs, show_progress_bar=False)

    before_ranks = []
    after_ranks = []
    before_evidence_ranks = []
    after_evidence_ranks = []
    search_ms = []
    rerank_ms = []
    with TemporaryDirectory(prefix="inferops-rerank-") as scratch, Ollama(args.ollama_url) as ollama:
        index = Index(Path(scratch) / "index.sqlite", OllamaEmbedding(ollama, "bge-m3:latest"))
        meta = index.rebuild(project / "runbooks")
        print(f"语料 {meta['documents']} 份手册，{meta['chunks']} 个片段", flush=True)

        # Load and warm the model before measuring any queries.
        score_pairs([("测试请求", "测试候选片段")])
        for number, case in cases:
            question, expected = case["query"], case["document"]
            started = perf_counter()
            candidates = index.search(question, mode="hybrid", limit=5)[:args.top_k]
            search_ms.append((perf_counter() - started) * 1000)

            started = perf_counter()
            ordered = rerank(question, candidates, score_pairs)
            rerank_ms.append((perf_counter() - started) * 1000)
            reordered = [row.chunk for row in ordered]
            before = first_document_rank(candidates, expected)
            after = first_document_rank(reordered, expected)
            before_ranks.append(before)
            after_ranks.append(after)

            print(f"\n第 {number} 题 {question}")
            print(f"预期 {expected} | 正确手册名次 {before or '未召回'} → {after or '未召回'}")
            evidence_text = case.get("evidence_text")
            if evidence_text:
                evidence_before = first_document_rank(candidates, expected, evidence_text=evidence_text)
                evidence_after = first_document_rank(reordered, expected, evidence_text=evidence_text)
                before_evidence_ranks.append(evidence_before)
                after_evidence_ranks.append(evidence_after)
                print(f"答案段落名次 {evidence_before or '未召回'} → {evidence_after or '未召回'}")
            for position, row in enumerate(ordered, 1):
                print(f"  #{position} 原 #{row.rank_before} | {row.score:.4f} | {row.chunk.citation_id}")
            print(f"检索 {search_ms[-1]:.1f} ms | 重排新增 {rerank_ms[-1]:.1f} ms", flush=True)

    print()
    print_metrics("手册重排前", before_ranks, args.top_k)
    print_metrics("手册重排后", after_ranks, args.top_k)
    if before_evidence_ranks:
        print_metrics("段落重排前", before_evidence_ranks, args.top_k)
        print_metrics("段落重排后", after_evidence_ranks, args.top_k)
    print(f"检索中位耗时 {median(search_ms):.1f} ms | 重排中位新增 {median(rerank_ms):.1f} ms")


if __name__ == "__main__":
    main()
