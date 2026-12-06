import base64
import json
import math
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class EmbeddingError(Exception):
    pass


class Embedder:
    def __init__(self, url: str, model: str, api_key: str = "", *, timeout: float = 60):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Embedding request timeout must be a positive number of seconds")
        self.url = url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        # Bump the version when changing the prompts or chunking.
        self.configuration = json.dumps([self.model, 1])

    def document(self, text: str) -> tuple[float, ...]:
        return self._embed(f"title: none | text: {text}")

    def query(self, text: str) -> tuple[float, ...]:
        return self._embed(f"task: search result | query: {text}")

    def image(self, data: bytes, mime: str) -> tuple[float, ...]:
        encoded = base64.b64encode(data).decode("ascii")
        return self._embed([{"content": [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}
        ]}])

    def _embed(self, value: str | list) -> tuple[float, ...]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(
            f"{self.url}/v1/embeddings",
            data=json.dumps({
                "input": value, "model": self.model, "encoding_format": "float",
            }).encode(),
            headers=headers,
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.load(response)
        except HTTPError as error:
            with error:
                detail = error.read(512).decode(errors="replace")
            raise EmbeddingError(f"Embedding server returned HTTP {error.code}: {detail}") from error
        except (URLError, OSError) as error:
            reason = error.reason if isinstance(error, URLError) else error
            if isinstance(reason, TimeoutError):
                raise EmbeddingError(
                    f"Embedding request timed out (HTTP timeout: {self.timeout:g}s)"
                ) from error
            raise EmbeddingError(f"Could not reach embedding server: {error}") from error
        except ValueError as error:
            raise EmbeddingError("Embedding server returned invalid JSON") from error

        try:
            vector = tuple(float(item) for item in payload["data"][0]["embedding"])
            norm = math.hypot(*vector)
        except (KeyError, IndexError, TypeError, ValueError, OverflowError) as error:
            raise EmbeddingError("Embedding server returned an invalid vector") from error
        if not math.isfinite(norm) or not norm:
            raise EmbeddingError("Embedding server returned a zero or non-finite vector")
        return tuple(item / norm for item in vector)
