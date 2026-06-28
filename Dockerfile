FROM healthcare-ai-test:latest

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install v2-specific packages from pre-downloaded wheels (no internet needed)
COPY wheels/ /tmp/wheels/
RUN pip install --no-cache-dir --no-index --find-links /tmp/wheels \
    rank-bm25==0.2.2 \
    "python-jose==3.3.0" \
    structlog==24.1.0 \
    && rm -rf /tmp/wheels

# Copy v2 application code and data
COPY app/  ./app/
COPY data/ ./data/

RUN mkdir -p /app/vector_store /app/db

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
