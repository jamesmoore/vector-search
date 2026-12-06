FROM python:3.13-slim-trixie AS llama-build
ARG LLAMA_CPP_VERSION=b12977
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake git libssl-dev \
    && rm -rf /var/lib/apt/lists/*
# GGML enables several optional x86 instructions even with GGML_NATIVE=OFF.
RUN git clone --depth 1 --branch "${LLAMA_CPP_VERSION}" https://github.com/ggml-org/llama.cpp.git /src/llama.cpp \
    && cmake -S /src/llama.cpp -B /build -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DLLAMA_OPENSSL=ON \
        -DGGML_SSE42=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_BMI2=OFF \
        -DGGML_FMA=OFF -DGGML_F16C=OFF \
        -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF \
    && cmake --build /build --target llama-server --parallel 2

FROM python:3.13-slim-trixie
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 VECTOR_SCAN_DB=/data/index.sqlite3 \
    HF_HOME=/models/huggingface LLAMA_CACHE=/models/llama.cpp
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libgomp1 libssl3t64 libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 app && useradd --uid 10001 --gid app app \
    && install -d -o app -g app /data /models
COPY --from=llama-build /build/bin/llama-server /usr/local/bin/llama-server
COPY vector_scan/ /app/vector_scan/
USER app
STOPSIGNAL SIGINT
ENTRYPOINT ["python", "-m", "vector_scan"]
