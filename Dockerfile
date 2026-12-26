FROM python:3.12.16-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app
COPY pyproject.toml requirements-docker.lock ./
RUN --mount=type=cache,target=/root/.cache/pip python - <<'PY'
import subprocess
import sys
import tomllib

with open("pyproject.toml", "rb") as f:
    project = tomllib.load(f)["project"]
deps = project["dependencies"]
for group in ("web", "retrieval", "vectors", "agent"):
    deps.extend(project["optional-dependencies"][group])
pip = [sys.executable, "-m", "pip"]
subprocess.run([*pip, "install", "--no-compile", "-c", "requirements-docker.lock", *deps], check=True)
subprocess.run([*pip, "check"], check=True)
PY

RUN groupadd --gid 10001 techspec \
    && useradd --uid 10001 --gid techspec --create-home --shell /usr/sbin/nologin techspec \
    && install -d -o techspec -g techspec /app/data /cache

ENV PYTHONPATH=/app/src \
    FASTEMBED_CACHE_PATH=/cache/fastembed \
    HF_HOME=/cache/huggingface

COPY src/tech_specs/*.py ./src/tech_specs/
COPY scripts/*.py ./scripts/
COPY --chown=techspec:techspec data/manifest.json ./data/

USER techspec
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).close()"]
CMD ["python", "-m", "streamlit", "run", "scripts/web_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
