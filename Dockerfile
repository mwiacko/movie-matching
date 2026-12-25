FROM python:3.13-slim
# curl: prepare.py pobiera nim zbiory
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY *.py app.html ./
COPY assets assets
ENV PYTHONUNBUFFERED=1 BIND=0.0.0.0
EXPOSE 8765
CMD ["python", "app.py", "--no-browser"]
