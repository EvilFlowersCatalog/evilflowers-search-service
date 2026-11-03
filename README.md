# evilflowers-search-service

FastAPI over Milvus Lite (semantic search) and Elasticsearch (keyword search). It is the catalog's
OPDS 2.0 search backend behind `SEARCH_SERVICE_URL` (`apps/api/services/search_service_client.py`);
`evilflowers-text-service` indexes documents into it.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Milvus and Elasticsearch status |
| `POST /index` | Index a document's chunks (called by text-service) |
| `DELETE /documents/{id}` | Remove a document |
| `POST /search/semantic` | Embedding search |
| `POST /search/elasticsearch` | Keyword search |
| `GET /documents/{id}/chunks` | Chunks of a document |

## Running

```bash
docker run -p 8001:8001 -v search-data:/data -v models:/models \
  -e ELASTICSEARCH_HOST=http://elasticsearch:9200 ghcr.io/evilflowerscatalog/evilflowers-search-service:main
```

Milvus Lite keeps its index in `MILVUS_LITE_DB` (default `/data/milvus_lite.db`); set `MILVUS_HOST`
to use a Milvus server instead. Without Elasticsearch the service starts and semantic search works;
keyword search fails until Elasticsearch is reachable. See `.env.example` for every setting.

Images are published by CI to `ghcr.io/evilflowerscatalog/evilflowers-search-service`: `:main` on
every push to `main`, semver tags on `v*.*.*` tags.
