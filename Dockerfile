FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY data_pipeline ./data_pipeline
COPY evaluation ./evaluation
COPY monitoring ./monitoring
COPY serving ./serving
COPY training ./training
COPY configs ./configs
COPY docs ./docs

EXPOSE 8080

CMD ["python", "-m", "serving.dev_server", "--host", "0.0.0.0", "--port", "8080"]
