# REST API

`schemaforge serve` starts a FastAPI app. The model loads at startup, and requests are served one
at a time because the CPU is the bottleneck.

## `POST /extract`

```json
{
  "document": "INVOICE #INV-2024-0412 ...",
  "schema": {"type": "object", "properties": {"invoice_number": {"type": "string"}}},
  "strategy": "fieldwise",
  "k": 1,
  "cards": true,
  "constrained": true
}
```

The response contains `data`, `parsed`, `compliant`, `fully_valid`, `errors`, `post_errors`,
`grounding_rate`, `metrics`, and `fields` (one entry per field, with its card source and time). An
unsupported schema returns 422.

## `GET /health`

```json
{"status": "ok", "model_loaded": true, "model": "Qwen/Qwen3.5-0.8B"}
```

## `POST /prompts/show`

Send `{"schema": {...}}` to get the card chosen for every field.

```bash
curl -s localhost:8000/extract -H "content-type: application/json" \
     -d @request.json | jq .data
```
