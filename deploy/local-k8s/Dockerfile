ARG BASE_IMAGE=ubuntu:26.04
FROM ${BASE_IMAGE} AS runtime
COPY deploy/local-k8s/install-packages.sh /usr/local/bin/install-packages
RUN sh /usr/local/bin/install-packages python3 libstdc++6

FROM runtime AS build
RUN sh /usr/local/bin/install-packages build-essential cmake
ADD source.tar /source
RUN cmake -S /source -B /build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_METAL=OFF -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8-a \
    -DGGML_VULKAN=OFF -DGGML_SYCL=OFF -DGGML_OPENCL=OFF -DGGML_RPC=OFF \
    -DGGML_BLAS=OFF -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_COMMIT=1579b02545274244eb159d204218d8dfab37baf0 -DLLAMA_BUILD_NUMBER=1 \
    && cmake --build /build --parallel 4 --target llama-server

FROM runtime
COPY --from=build /build/bin/ /app/
COPY src /app/src
COPY scripts/k8s-client.py /app/scripts/k8s-client.py
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1
USER 1000:1000
WORKDIR /app
CMD ["/app/llama-server", "--version"]
