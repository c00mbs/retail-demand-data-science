FROM python:3.12-slim
WORKDIR /app
COPY src/ src/
COPY eval/ eval/
COPY config.example.json .
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1
# Default: run the deterministic evaluation. Override with
#   docker run <image> python -m retail_demand_ds config.example.json
CMD ["python", "eval/run_eval.py"]
