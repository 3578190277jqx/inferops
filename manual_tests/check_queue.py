from inferops.benchmark import PROMPT, benchmark
from inferops.ollama import Ollama
from inferops.evaluation import from_benchmark
from pathlib import Path
from tempfile import TemporaryDirectory

from inferops.index import Index
from inferops.ollama import OllamaEmbedding
from inferops.workflow import Diagnose


model = "qwen2.5:7b"

with Ollama("http://127.0.0.1:11434") as ollama:
    # 先预热，避免把首次加载模型的时间混入两组对照。
    ollama.generate(model, PROMPT, output_limit=64)

    for concurrency in (1, 2):
        report = benchmark(
            ollama,
            model,
            requests=4,
            concurrency=concurrency,
            admission_slots=1,
            output_limit=64,
        )

        summary = report["summary"]
        print(f"并发 {concurrency}")
        print("排队 p95（ms）", summary["queue_p95_ms"])
        print("发送后首 token p95（ms）", summary["ttft_p95_ms"])
        print("端到端首 token p95（ms）", summary["end_to_end_ttft_p95_ms"])
        print("失败请求数", summary["failed"])



incident = from_benchmark(report)
print(incident.model_dump_json(indent=2))
project = Path(__file__).resolve().parents[1]

with TemporaryDirectory() as temp_dir, Ollama("http://127.0.0.1:11434") as ollama:
    state = Path(temp_dir)
    index = Index(state / "index.sqlite", OllamaEmbedding(ollama, "bge-m3:latest"))
    index.rebuild(project / "runbooks")

    graph = Diagnose(state / "checkpoints.sqlite", index, generate=None)
    result = graph.run(incident)

    print("诊断", result["finding"]["cause"])
    print("引用", result["citations"])
    print("回放一致", graph.replay(result["run_id"]) == result)