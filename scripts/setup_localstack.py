#!/usr/bin/env python3
"""
scripts/setup_localstack.py

Creates the required S3 bucket in LocalStack for local development.

Run this once after starting the Docker environment:
    docker-compose up -d
    python scripts/setup_localstack.py

What it does:
  1. Connects to LocalStack at localhost:4566
  2. Creates the S3 bucket defined in config (S3_MODEL_BUCKET)
  3. Uploads a test object to verify read/write works
  4. Lists the bucket contents to confirm
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import boto3
from botocore.exceptions import ClientError

from src.config import settings


def get_s3():
    return boto3.client(
        "s3",
        endpoint_url=settings.aws_endpoint_url,
        aws_access_key_id=settings.aws_access_key_id,
        aws_secret_access_key=settings.aws_secret_access_key,
        region_name=settings.aws_region,
    )


def setup() -> None:
    s3 = get_s3()
    bucket = settings.s3_model_bucket

    print(f"Connecting to LocalStack at {settings.aws_endpoint_url}...")

    # Create bucket
    try:
        s3.head_bucket(Bucket=bucket)
        print(f"[OK] Bucket '{bucket}' already exists.")
    except ClientError:
        s3.create_bucket(Bucket=bucket)
        print(f"[CREATED] Bucket '{bucket}' created.")

    # Verify write
    s3.put_object(
        Bucket=bucket,
        Key="health/setup-check.txt",
        Body=b"LocalStack setup verified.",
        ContentType="text/plain",
    )
    print("[OK] Write test passed.")

    # Verify read
    response = s3.get_object(Bucket=bucket, Key="health/setup-check.txt")
    content = response["Body"].read()
    assert content == b"LocalStack setup verified."
    print("[OK] Read test passed.")

    # List bucket
    result = s3.list_buckets()
    buckets = [b["Name"] for b in result.get("Buckets", [])]
    print(f"[OK] Buckets in LocalStack: {buckets}")

    print(f"\nLocalStack setup complete. Ready to train.")
    print(f"  Next step: python scripts/generate_dataset.py")
    print(f"  Then     : python scripts/train.py")


if __name__ == "__main__":
    setup()
