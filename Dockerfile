# IntelliNav AI edge engine (CPU-only; runs on x86-64 and arm64 boards such as Jetson / Raspberry Pi 5)
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY idr_engine ./idr_engine
COPY models/idrnet ./models/idrnet
COPY configs ./configs
RUN pip install --no-cache-dir pyyaml . && rm -rf /root/.cache
# Runtime uses the dependency-free numpy networks: no torch needed on the device.
ENTRYPOINT ["idr"]
CMD ["--help"]
