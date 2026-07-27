<<<<<<< HEAD
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

RUN groupadd --system appuser \
    && useradd \
        --system \
        --gid appuser \
        --create-home \
        appuser

COPY pyproject.toml README.md ./

COPY fraud_platform ./fraud_platform
COPY app ./app
COPY models ./models
COPY data ./data
COPY scripts ./scripts

RUN python -m pip install \
        --upgrade \
        pip \
        setuptools \
        wheel \
    && python -m pip install .

RUN chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

HEALTHCHECK \
    --interval=30s \
    --timeout=5s \
    --start-period=30s \
    --retries=3 \
    CMD python -c "\
import urllib.request; \
urllib.request.urlopen(\
'http://127.0.0.1:8501/_stcore/health', \
timeout=3\
).read()\
" || exit 1

CMD [
    "python",
    "-m",
    "streamlit",
    "run",
    "app/streamlit_app.py"
]
=======
FROM python:3.11

WORKDIR /app

COPY . .

RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 8501

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0"]
>>>>>>> 170f574c2905c65640ed47cf2a686c5143851cde
