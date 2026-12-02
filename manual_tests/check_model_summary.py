from inferops.ollama import Ollama
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from inferops.incident import Incident
from inferops.index import Index
from inferops.ollama import OllamaEmbedding, ProviderError
from inferops.workflow import Diagnose

schema = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "citations"],
}

prompt = (
    "唯一观测：OBS-1 记录上游返回 HTTP 429。\n"
    "用一句中文重述观测，并写明具体限流原因尚未确认。\n"
    '返回 JSON，citations 必须为 ["OBS-1"]。'
)

with Ollama("http://127.0.0.1:11434") as ollama:
    result = ollama.generate(
        "qwen2.5:7b", prompt, output_limit=128, json_format=schema
    )
    print(result.text)
    project = Path(__file__).resolve().parents[1]
    incident = Incident.model_validate_json(
        (project / "examples" / "upstream-429.json").read_text(encoding="utf-8-sig")
    )

    with TemporaryDirectory() as temp_dir, Ollama("http://127.0.0.1:11434") as ollama:
        state = Path(temp_dir)
        index = Index(state / "index.sqlite", OllamaEmbedding(ollama, "bge-m3:latest"))
        index.rebuild(project / "runbooks")


        def generate_summary(payload):
            evidence = json.dumps(payload["evidence"], ensure_ascii=False)
            prompt = (
                "用一句中文重述下面的观测，写明具体限流原因尚未确认。"
                "在 citations 中列出观测的 id。\n"
                f"观测：{evidence}"
            )
            response = ollama.generate(
                "qwen2.5:7b", prompt, output_limit=128, json_format=schema
            )
            try:
                return json.loads(response.text)
            except json.JSONDecodeError as exc:
                raise ProviderError("invalid_json") from exc


        graph = Diagnose(state / "checkpoints.sqlite", index, generate=generate_summary)
        result = graph.run(incident)
        print("诊断", result["finding"]["cause"])
        print("摘要来源", result["mode"])
        print("摘要", result["summary"])
        print("引用", result["citations"])
        print("模型错误", result["provider_error"])


        def invalid_summary(_payload):
            return {
                "summary": "这是一条故意注入的测试摘要。",
                "citations": ["OBS-999"],
            }


        fallback_graph = Diagnose(
            state / "checkpoints.sqlite", index, generate=invalid_summary
        )
        fallback = fallback_graph.run(incident)

        print("降级后来源", fallback["mode"])
        print("降级后模型错误", fallback["provider_error"])
        print("降级后引用", fallback["citations"])
        assert fallback["mode"] == "rules", "错误引用应触发规则降级"
        assert fallback["provider_error"] == "invalid_citations"
        assert "OBS-1" in fallback["citations"] and "OBS-999" not in fallback["citations"]
