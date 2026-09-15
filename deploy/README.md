# Serverless deploy — AWS Lambda + API Gateway

Runs the exact same FastAPI service on **AWS Lambda** behind an **API Gateway HTTP API**,
with the infrastructure defined as code in [`template.yaml`](template.yaml) using **AWS SAM**
(which compiles to **CloudFormation**). No servers to manage; you pay per request.

```
Client ──HTTP──▶ API Gateway (HTTP API) ──▶ Lambda (Mangum → FastAPI app) ──▶ answer
```

## How it works

- **Mangum** ([`lambda_handler.py`](lambda_handler.py)) adapts the ASGI app to the Lambda
  event/response format — the same `gaprag.api:app` runs both under Uvicorn and on Lambda.
- **API Gateway HTTP API** fronts the function and routes every path/method to it
  (`/{proxy+}` + `ANY`).
- **SAM template** declares the function, runtime, memory, timeout, env vars and the API
  event — one file, reproducible, versioned. `sam deploy` turns it into a CloudFormation stack.

## Deploy

Prerequisites: an AWS account, the **AWS CLI** (configured with credentials) and the
**AWS SAM CLI**, plus Docker for a clean binary build.

```bash
cd deploy
sam build --use-container      # builds in a Lambda-like image so binary wheels resolve
sam deploy --guided            # first time: pick stack name, region, confirm
```

`sam deploy` prints the **ApiUrl** output. Test it:

```bash
curl -s "$API_URL/health"
curl -s -X POST "$API_URL/chat" -H 'content-type: application/json' \
  -d '{"query":"What is RAG?"}'
```

Tear down with `sam delete`.

## Production considerations (the real trade-offs)

- **Binary dependencies:** `faiss-cpu` and `numpy` ship native wheels, so build with
  `--use-container` (or a Lambda layer). The vector store falls back to NumPy when FAISS
  isn't present, which also keeps the package lean if you drop the FAISS wheel.
- **The index is state; Lambda is stateless.** The function's filesystem is read-only except
  `/tmp`. Options: bake a prebuilt index into the package/layer, or store it in **S3** and
  load it into `/tmp` on cold start. Rebuild the index offline, never per request.
- **Secrets:** never hardcode API keys. Inject provider keys via Lambda environment
  variables or **AWS Secrets Manager**; the code reads them from the environment.
- **Cold starts:** first request pays init latency. Mitigate with provisioned concurrency,
  smaller packages, and lazy model loading (already lazy here).
- **Scaling & cost:** Lambda scales to zero and per request — great for spiky traffic. For
  steady high load, compare against **ECS/Fargate** (containers) on cost and latency.

## Extending toward a full serverless stack

- **DynamoDB** — persist per-request traces (route, latency, tokens, cost) for analytics.
- **SQS** — offload slow ingestion to an async worker Lambda.
- **CloudFront** — cache and serve the embeddable widget/static assets at the edge.
