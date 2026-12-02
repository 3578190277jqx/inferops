from dataclasses import dataclass
from ipaddress import ip_address
import json
from time import perf_counter
from urllib.parse import urlsplit

import httpx


class ProviderError(RuntimeError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class Generation:
    text: str
    ttft_ms: float
    total_ms: float
    load_ms: float
    input_tokens: int
    output_tokens: int


class Ollama:
    def __init__(self, base_url: str, *, transport=None, timeout: float = 60):
        url = urlsplit(base_url)
        host = url.hostname or ""
        if host != "localhost":
            try:
                local = ip_address(host).is_loopback
            except ValueError:
                local = False
        else:
            local = True
        if not local or url.scheme != "http" or url.username is not None or url.path not in ("", "/") or url.query or url.fragment:
            raise ValueError("Ollama must use a loopback HTTP origin")
        self.http = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout, transport=transport,
            follow_redirects=False, trust_env=False,
        )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.http.close()

    @staticmethod
    def check(response: httpx.Response):
        if not response.is_success:
            raise ProviderError(f"http_{response.status_code}")

    def document(self, method: str, path: str, **kwargs) -> dict:
        try:
            response = self.http.request(method, path, **kwargs)
            self.check(response)
            data = response.json()
            if not isinstance(data, dict):
                raise ProviderError("malformed_payload")
            return data
        except httpx.TimeoutException as exc:
            raise ProviderError("timeout") from exc
        except httpx.TransportError as exc:
            raise ProviderError("unreachable") from exc
        except ValueError as exc:
            raise ProviderError("malformed_payload") from exc

    def identity(self, model: str) -> str:
        models = self.document("GET", "/api/tags").get("models", [])
        for item in models:
            if model in (item.get("model"), item.get("name")) and item.get("digest"):
                return f"{model}@{item['digest']}"
        raise ProviderError("model_not_installed")

    def generate(
        self, model: str, prompt: str, *, output_limit: int = 96, json_format: dict | None = None,
    ) -> Generation:
        body = {
            "model": model, "prompt": prompt, "stream": True, "keep_alive": "3m",
            "options": {"temperature": 0, "num_ctx": 3072, "num_predict": output_limit},
        }
        if json_format is not None:
            body["format"] = json_format
        started = perf_counter()
        first, parts = None, []
        try:
            with self.http.stream("POST", "/api/generate", json=body) as response:
                self.check(response)
                for line in response.iter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    if "error" in event:
                        raise ProviderError("stream_error")
                    content = event.get("response", "")
                    if content:
                        if first is None:
                            first = perf_counter()
                        parts.append(content)
                    if event.get("done") is True:
                        if first is None:
                            raise ProviderError("empty_output")
                        elapsed = (perf_counter() - started) * 1000
                        return Generation(
                            "".join(parts), (first - started) * 1000, elapsed,
                            event.get("load_duration", 0) / 1e6,
                            event.get("prompt_eval_count", 0), event.get("eval_count", 0),
                        )
        except httpx.TimeoutException as exc:
            raise ProviderError("timeout") from exc
        except httpx.TransportError as exc:
            raise ProviderError("unreachable") from exc
        except (ValueError, TypeError, AttributeError) as exc:
            raise ProviderError("malformed_payload") from exc
        raise ProviderError("incomplete")


class OllamaEmbedding:
    def __init__(self, server: Ollama, model: str):
        self.server, self.model = server, model

    @property
    def identity(self) -> str:
        return self.server.identity(self.model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        data = self.server.document("POST", "/api/embed", json={
            "model": self.model, "input": texts, "truncate": False, "keep_alive": "3m",
        })
        return data["embeddings"]
