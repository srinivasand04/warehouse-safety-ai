# API image, also used by the notifier: FastAPI + Kafka consumer. No torch/OpenCV: the vision pipeline runs elsewhere.
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY pyproject.toml README.md ./
COPY core core
COPY risk risk
COPY api api
COPY notify notify
RUN pip install --no-cache-dir "numpy>=1.26,<3" "pydantic>=2.7" "pydantic-settings>=2.3" "pyyaml>=6.0" \
      "aiokafka>=0.11" "fastapi>=0.115" "uvicorn[standard]>=0.30" "sqlalchemy[asyncio]>=2.0.30" \
      "asyncpg>=0.29" "alembic>=1.13" "scipy>=1.11" "httpx>=0.27" "pillow>=10.1" "tzdata"
COPY alembic.ini ./
COPY configs configs
RUN useradd --create-home app
USER app
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && exec python -m api.main"]
