import time

import boto3
from botocore.exceptions import EndpointConnectionError

client = boto3.client('s3', endpoint_url='http://minio:9000', region_name='us-east-1')
for attempt in range(30):
    try:
        buckets = {item['Name'] for item in client.list_buckets()['Buckets']}
        break
    except EndpointConnectionError:
        if attempt == 29:
            raise
        time.sleep(2)
for name in {'mlflow-artifacts', 'dvc-storage'} - buckets:
    client.create_bucket(Bucket=name)
