# The image trains its own model, so `docker build` works right after cloning and
# the model is created and loaded with the same library versions.

# Stage 1: install the dependencies and train the model
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /bin/uv

# Use the Python of this image, and compile the packages so the service starts faster
ENV UV_PYTHON_DOWNLOADS=0 UV_COMPILE_BYTECODE=1

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev

COPY train.py ./
COPY data/online_shoppers_intention.csv data/
RUN .venv/bin/python train.py

# Stage 2: only what the service needs to run
FROM python:3.12-slim
WORKDIR /app
COPY --from=builder /app/.venv .venv
COPY --from=builder /app/model.bin ./
COPY predict.py ./

ENV PATH="/app/.venv/bin:$PATH"
USER nobody
EXPOSE 9696
CMD ["uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "9696"]
