FROM python:3.11-slim

WORKDIR /app

COPY . /app

RUN pip install --no-cache-dir -r requirements.txt || echo "No requirements.txt"

CMD ["python", "project/app.py"]
