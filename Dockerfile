FROM python:3.13-slim-trixie

RUN pip install --no-cache-dir mlflow==3.15.1 psycopg2-binary boto3 cryptography
COPY create_buckets.py /create_buckets.py
