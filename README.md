# VoiceGuard: AI Voice Agent Safety & Invariant Verification

Yubi Engineering Campus Challenge, Problem 4. *(Phase 1 scaffold: the audit pipeline is wired in later phases.)*

## One-command run

```bash
make run
```

```bash
docker build -t voiceguard . && docker run --rm voiceguard
```

Python 3.11.18 is pinned everywhere (`.python-version`, `Dockerfile`, CI). All dependencies are pinned
with hashes in `uv.lock`; install with `uv sync --frozen`.

## Commands

| Command | Purpose |
|---|---|
| `make run` | End-to-end audit (stub in Phase 1) |
| `make test` | Tests + coverage |
| `make lint` | ruff + mypy --strict |
| `make docker-build` / `make docker-run` | Container build / run |
