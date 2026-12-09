# Deployment

## Single-process deployment (the intended target)

FastAPI serves the REST API under `/api` and the compiled React client for every
other path, so one process on one port is the whole application.

### Build

```bash
pip install -r requirements.txt
(cd web && npm ci && npm run build)       # Node.js 20+; produces web/dist
```

### Run

```bash
python -m metriguard.api --host 0.0.0.0 --port 8000
```

Put it behind an HTTPS reverse proxy (nginx, Caddy, a platform load balancer).
Camera capture requires a secure context, and the session cookie should only travel
over TLS.

### Configuration

| Variable | Purpose |
| --- | --- |
| `SESSION_SECRET` | Signs session cookies. If unset, a random key is created once in `data/.session_secret`. Set it explicitly when running several instances. |
| `DATABASE_URL` | SQLite by default; PostgreSQL for durability (see below) |
| `SEED_DEMO_DATA` | `true` seeds demonstration accounts and scenarios on first start |
| `WEB_DIST` | Alternative location of the compiled client |
| `PROVIDER`, `MODEL`, `GEMINI_API_KEY` | Optional extraction assist |

### System dependencies

`packages.txt` lists two apt packages, `libgl1` and `libglib2.0-0`. The full
`opencv_python` build links `libGL.so.1` and `libgthread-2.0.so.0`; without them the
app fails at import with `ImportError: libGL.so.1: cannot open shared object file`.

**Do not pin both `opencv-python` and `opencv-python-headless`.** They install to the
same `cv2/` directory and the winner depends on install order.

### Post-deployment checklist
- [ ] `GET /api/health` returns `{"status": "ok"}`
- [ ] Sign-in page renders; a demonstration account signs in
- [ ] Dashboard shows seeded inspections
- [ ] New inspection → Demo 2 → Run analysis produces findings
- [ ] OCR evidence tab highlights a hovered line
- [ ] Generate report downloads a valid PDF
- [ ] Camera capture prompts for permission (HTTPS only)

## Constraints and consequences

| Constraint | Consequence | Mitigation |
| --- | --- | --- |
| Ephemeral filesystem (some hosts) | SQLite is recreated on restart/redeploy | Mount a volume for `data/`, or set `DATABASE_URL` to managed PostgreSQL |
| Small instances (~1 GB) | torch/paddle OCR is not viable | RapidOCR on ONNX Runtime fits comfortably |
| CPU only | No GPU | Pipeline is CPU-native, ~0.4 s/image |
| Single process | Not sized for many concurrent users | Fine for demonstration and pilot use |

## Migrating to production

### PostgreSQL
```bash
DATABASE_URL=postgresql+psycopg://user:pass@host:5432/metriguard
```
No model changes are required — every column type is portable and `LargeBinary`
maps to `BYTEA`. Add `psycopg[binary]` to `requirements.txt`.

### Object storage for images
Replace the `image_data` / `processed_data` BLOB columns with object keys and add a
storage adapter. The only writers are `pipeline._persist_images` and
`repository.add_manual_evidence`.

### Container deployment
```dockerfile
FROM node:22-slim AS web
WORKDIR /web
COPY web/package*.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.14-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0     && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
COPY --from=web /web/dist ./web/dist
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["python", "-m", "metriguard.api", "--host", "0.0.0.0", "--port", "8000"]
```

### Before any real enforcement use
- Replace the built-in auth with an identity provider (SSO/OIDC)
- Server-side session revocation (sessions are currently signed cookies)
- Encryption at rest, rate limiting on sign-in, account lockout
- Rotate out the published demo credentials
- Independent security review
