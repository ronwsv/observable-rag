"""AWS Lambda entry point.

Adapts the FastAPI ASGI app to AWS Lambda + API Gateway (HTTP API) using Mangum, so
the exact same service also runs fully serverless — no servers to manage, pay per
request. The infrastructure is defined as code in ``template.yaml`` (AWS SAM, which
compiles to CloudFormation). See ``deploy/README.md`` for the deploy steps.
"""

from mangum import Mangum

from gaprag.api import app

# API Gateway / Lambda events in, ASGI out. `handler` is the Lambda entry point.
handler = Mangum(app)
