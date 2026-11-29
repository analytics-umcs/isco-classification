FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends tzdata \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

RUN groupadd --gid 10001 streamlit \
    && useradd --uid 10001 --gid streamlit --create-home streamlit \
    && install -d -o streamlit -g streamlit /app/data

COPY app.py ess_var_metadata_pl_respondent.json ess_var_metadata_pl_partner.json ./
COPY .streamlit/config.toml .streamlit/config.toml
COPY assets/ assets/
COPY isco_embeddings/ isco_embeddings/

USER streamlit
EXPOSE 8501

HEALTHCHECK --interval=10s --timeout=5s --start-period=20s \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).close()"]

CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
