FROM python:3.12-slim
WORKDIR /worker
COPY pyproject.toml worker.py ./
RUN pip install --no-cache-dir .
CMD ["python", "worker.py", "--self-test"]
