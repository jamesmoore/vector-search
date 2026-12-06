import json
import shutil
import signal
import socket
import subprocess
import sys
from contextlib import contextmanager
from tempfile import TemporaryFile
from time import monotonic, sleep
from typing import Iterator
from urllib.error import HTTPError
from urllib.request import ProxyHandler, build_opener

from .embedding import EmbeddingError

MODEL_REPO = "ggml-org/embeddinggemma-2-GGUF:BF16"
HOST = "127.0.0.1"


@contextmanager
def local_server(port: int, model: str, startup_timeout: float) -> Iterator[str]:
    if binary := shutil.which("llama-server"):
        command = [binary]
    elif binary := shutil.which("llama"):
        command = [binary, "serve"]
    else:
        raise EmbeddingError(
            "Install llama-server or llama on PATH, or set VECTOR_SCAN_URL to an existing server"
        )

    try:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((HOST, port))
    except OSError as error:
        raise EmbeddingError(
            f"Cannot bind llama.cpp to {HOST}:{port}: {error}. "
            "Choose another --port or set VECTOR_SCAN_URL to use an existing server"
        ) from error

    url = f"http://{HOST}:{port}"
    command.extend([
        "-hf", MODEL_REPO, "--alias", model, "--host", HOST, "--port", str(port),
        "--embeddings", "--pooling", "mean", "--ctx-size", "8192",
        "--batch-size", "2048", "--ubatch-size", "2048", "--parallel", "1",
    ])
    print(f"Starting llama.cpp at {url}. First use may download {MODEL_REPO}.", file=sys.stderr)
    with TemporaryFile() as log:
        with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log) as process:
            try:
                _wait_for_ready(process, url, startup_timeout)
                print(f"llama.cpp is ready at {url}", file=sys.stderr)
                yield url
            except EmbeddingError:
                log.seek(0, 2)
                log.seek(max(0, log.tell() - 4096))
                if tail := log.read().decode(errors="replace").strip():
                    print(tail, file=sys.stderr)
                raise
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


def _wait_for_ready(process: subprocess.Popen, url: str, timeout: float) -> None:
    opener = build_opener(ProxyHandler({}))
    deadline = monotonic() + timeout
    while (remaining := deadline - monotonic()) > 0:
        if (status := process.poll()) is not None:
            if status == -signal.SIGILL:
                raise EmbeddingError(
                    "llama.cpp exited during startup with an illegal instruction (SIGILL). "
                    "Check that the llama.cpp build supports this CPU."
                )
            raise EmbeddingError(f"llama.cpp exited during startup with status {status}")
        try:
            with opener.open(f"{url}/health", timeout=min(remaining, 1)) as response:
                ready = json.load(response).get("status") == "ok"
        except HTTPError as error:
            error.close()
            ready = False
        except (OSError, ValueError, AttributeError):
            ready = False
        if ready and process.poll() is None:
            return
        sleep(min(remaining, 0.25))
    raise EmbeddingError(f"llama.cpp was not ready at {url} within {timeout:g} seconds")
