FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 make && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml Makefile ./
COPY config ./config
COPY kb ./kb
COPY src ./src
COPY ui ./ui
COPY tests ./tests
ENV PYTHONPATH=/app/src PYTHONIOENCODING=utf-8
# data/ and reports/ are volumes (see docker-compose.yml); the API key comes from .env at run time, never baked into the image
EXPOSE 8000 8501
CMD ["make", "api"]
