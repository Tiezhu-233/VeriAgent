FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src/ src/
COPY config/ config/
COPY tests/fixtures/ tests/fixtures/
RUN pip install --no-cache-dir ".[api]" && useradd --create-home appuser && mkdir runs && chown appuser runs
USER appuser
EXPOSE 8000
HEALTHCHECK CMD python -c "from urllib.request import urlopen; urlopen('http://localhost:8000/health/live', timeout=3)"
CMD ["uvicorn","src.api.app:create_app","--factory","--host","0.0.0.0","--port","8000"]
