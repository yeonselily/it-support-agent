# IT Support Agent

A serverless AI helpdesk agent on AWS. An employee asks an IT question; the agent searches a knowledge base, reads articles, and can look up or open support tickets, then answers with citations.

**Stack:** Python · AWS Lambda · API Gateway · S3 · DynamoDB · AWS SAM · Gemini (function calling + embeddings)

## Results

Retrieval evaluated on 20 test questions against a 200-article knowledge base:

| Metric | Score |
|---|---|
| Top-1 accuracy | 80% |
| Top-3 accuracy | 100% |
| MRR | 0.90 |

In all 4 top-1 misses, the correct article ranked 2nd. The article ranked above it was a similar article on the same topic (one was a near-duplicate).

## Architecture

```
 client ──POST /ask (x-api-key)──▶ API Gateway ──▶ Lambda (agent loop)
                                   (throttle +         │  ├─ Gemini: decide next step / write answer
                                    daily quota)       │  ├─ search_kb  → DynamoDB KbTable (embeddings) + cosine top-3
                                                       │  ├─ get_article→ S3 kb/<doc_id>.json (full text)
                                                       │  ├─ get_ticket → DynamoDB TicketsTable
                                                       │  └─ create_ticket → DynamoDB TicketsTable
 ingest.py (your laptop) ──embed──▶ Gemini; write ──▶ S3 + KbTable
```

**One request, step by step**
1. API Gateway checks the API key and rate limit, then invokes Lambda.
2. Lambda sends the question plus 4 tool descriptions to Gemini.
3. Gemini replies with a *function call* (e.g. `search_kb("wifi keeps dropping")`).
4. Lambda runs the tool: embeds the query, compares it to every article vector, returns the top 3.
5. Lambda sends the results back; Gemini either calls another tool or writes the final answer.
6. Max 5 rounds, then a safe fallback message.

## Design decisions

| Decision | Why | Trade-off / what I'd change at scale |
|---|---|---|
| Embeddings in **DynamoDB**, similarity search in Lambda | ~200 docs × 3 KB = tiny; no vector DB to run or pay for | Full scan is O(n). Past ~10k docs → OpenSearch Serverless, pgvector, or S3 Vectors |
| Vectors stored as **float32 binary**, 768 dims | 3 KB/item instead of ~15 KB as JSON numbers; well under DynamoDB's 400 KB item limit | Lower dims lose a little accuracy vs 3072 |
| Articles cached in Lambda memory | Warm requests skip the DynamoDB scan | New articles only show up after a cold start |
| Full text in **S3**, snippet in DynamoDB | Search returns short snippets (cheap tokens); agent fetches full text only when needed | One extra call for long answers |
| **Serverless** (Lambda + on-demand DynamoDB) | Pay per request, near $0 when idle, no servers to patch | Cold starts slow the first request |
| **API key + usage plan** on API Gateway | Stops strangers burning the Gemini quota | Real product would use Cognito / SSO per user |
| **Least-privilege IAM** | Lambda can only read the KB table, `GetItem`/`PutItem` on tickets (narrowed from full CRUD to the two actions the code uses), and read the bucket | — |
| No third-party Python packages in Lambda | Deploys with no build step or layers | Hand-written HTTP client instead of the Gemini SDK |
| Gemini key as a NoEcho parameter → env var | Simple, free | Secrets Manager would add rotation and hide it from the Lambda console (~$0.40/month) |
| **Lite model for eval-set generation** (`gemini-3.1-flash-lite`) | Free tier allowed only 20 requests/day on flash, so the question-writing script used the lite model; the agent itself runs `gemini-3.5-flash` | — |
| **Paced embedding** (batches of 90, 65 s pause) | Stays under the free tier's per-minute embedding limit | Ingesting 200 articles takes a few minutes |
| **Resumable eval-set generation** | Appends each question as it's written and skips finished ones, so a quota error doesn't lose work; `--fresh` backs up the old file instead of deleting it | — |
| **Deduplicate by normalized title** | The source dataset repeats articles; duplicates would make retrieval scores look worse than they are | Near-duplicates with different titles can still slip through |

## Data

Knowledge base: 200 entries sampled (seed 42, deduplicated by title) from
`B_troubleshooting.jsonl` in [benjaminmacklin/IT_Support](https://huggingface.co/datasets/benjaminmacklin/IT_Support)
on Hugging Face (MIT license). The raw dataset isn't included in this repo;
download it to `data/` and run `scripts/ingest.py` to rebuild the knowledge base.

## Deploy (about 30 minutes)

**Before anything:** in the AWS console go to Billing → Budgets → create a **$1 monthly budget** with an email alert.

Install: AWS CLI (`aws configure` with your access key), AWS SAM CLI, Python 3.12. Get a Gemini API key from Google AI Studio.

```bash
sam build
sam deploy --guided          # stack name: it-support-agent, region: us-east-2, paste Gemini key when asked
```
Copy the **Outputs** (ApiUrl, KbTable, TicketsTable, KbBucket).

Optional sanity check that your Gemini key and model names work:
```bash
curl "https://generativelanguage.googleapis.com/v1beta/models" -H "x-goog-api-key: $GEMINI_API_KEY" | grep '"name"'
```
To change the chat model, redeploy with `--parameter-overrides GeminiChatModel=<a listed model>`.

### Load the knowledge base
```bash
pip install boto3
export GEMINI_API_KEY=...  KB_TABLE=...  KB_BUCKET=...
python scripts/ingest.py data/sample_kb.jsonl          # smoke test with 8 sample articles
python scripts/ingest.py data/B_troubleshooting.jsonl --text-cols instruction,output --limit 200 --seed 42
```
Doc ids come from row order, so the eval questions only match if you use the same file and flags.

### Get your API key and ask a question
```bash
aws apigateway get-api-keys --include-values --query "items[0].value" --output text
export API_URL=<ApiUrl>  API_KEY=<value above>
python scripts/ask.py "My laptop won't connect to the office Wi-Fi"
python scripts/ask.py "Please open a ticket: VPN error 809 even on hotspot"
```

### Evaluate retrieval
```bash
python scripts/make_eval_set.py --n 20     # drafts 20 questions (resumable; --fresh starts over)
python scripts/eval_retrieval.py           # prints top-1, top-3, MRR; saves eval/results.json
```

### Run the tests (no AWS needed)
```bash
pip install -r requirements-dev.txt && pytest -q
```

### Tear down
```bash
sam delete    # empty the S3 bucket first if it complains
```

## Files
- `template.yaml` — all infrastructure (infrastructure as code)
- `src/agent/app.py` — Lambda handler, tool definitions, agent loop
- `src/agent/gemini.py` — Gemini REST client with retry/backoff
- `src/agent/retrieval.py` — normalize, pack/unpack, cosine top-k
- `src/agent/store.py` — DynamoDB + S3 access
- `scripts/` — ingest, eval set, eval, ask
- `tests/` — offline tests with a fake model and moto (in-memory AWS)

## Next steps
- Move model calls to Amazon Bedrock so data stays in the AWS account and IAM replaces the external API key
- Fit retries inside the Lambda timeout (deadline-aware retries, shorter request timeouts) and return a clear fallback instead of a 502
- Add observability: structured logs with request IDs, log retention, X-Ray tracing, and a CloudWatch alarm on errors
- Per-user auth with Amazon Cognito so users can only see their own tickets
- Hybrid search (keyword + vector) for exact error codes like "809"
- CI with GitHub Actions running the tests and `sam validate --lint` on each push
