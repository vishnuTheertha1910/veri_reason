# VeriReason service image (ARCHITECTURE §8.4, BUILD_PLAN Task 8.4).
# - python:3.12-slim (DEC-01);
# - core dependencies only, versions from requirements-lock.txt, with xgboost swapped for
#   xgboost-cpu at the same version (CPU inference only; much smaller, R1-15);
# - no nli extra: no torch, transformers or MiniCheck (DEC-09 = C, rules-only service);
# - no data and no model files: artifacts/, data/processed/ and results/model/ are mounted
#   read-only at run time (competition data must not be redistributed, DATA_PLAN §1);
# - secrets come from --env-file / -e at run time, never from the image.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, so a code change does not reinstall them (layer cache).
# constraints.txt = the lock without xgboost (replaced by xgboost-cpu, same version) and
# without the git-pinned MiniCheck line (pip refuses links as constraints; nli only).
# core.txt = pyproject's [project] dependencies, with xgboost renamed to xgboost-cpu.
COPY pyproject.toml requirements-lock.txt ./
RUN XGB_VERSION="$(grep -E '^xgboost==' requirements-lock.txt | cut -d= -f3)" \
 && grep -v -E '^(xgboost==|minicheck @)' requirements-lock.txt > /tmp/constraints.txt \
 && echo "xgboost-cpu==${XGB_VERSION}" >> /tmp/constraints.txt \
 && python -c "import tomllib; deps = tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']; print('\n'.join(d.replace('xgboost', 'xgboost-cpu', 1) if d.startswith('xgboost') else d for d in deps))" > /tmp/core.txt \
 && pip install -c /tmp/constraints.txt -r /tmp/core.txt

COPY README.md ./
COPY verireason ./verireason
RUN pip install --no-deps .

COPY configs ./configs

# Non-root user; it may write only the audit DB folder.
RUN useradd --create-home --uid 10001 app \
 && mkdir -p /app/results/service \
 && chown -R app /app/results
USER app

EXPOSE 8000
# The slim image has no curl, so the health check uses Python's urllib (R1-10).
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "verireason.service.api:app", "--host", "0.0.0.0", "--port", "8000"]
