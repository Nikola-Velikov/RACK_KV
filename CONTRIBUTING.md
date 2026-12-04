# Contributing

RACK-KV changes must preserve its scientific safety contract. Start with an issue describing the claim, evidence and intended execution mode.

```bash
python -m pip install -e ".[all,test]"
python -m pytest -q
python -m build
cd website && npm ci && npm run build
```

New codecs must remain independently decodable and report payload plus metadata bytes. New certificate backends must use directed rounding, include adversarial tests and fail closed on invalid arithmetic. New model families require a real forward/generation integration test; architectural similarity is not evidence of compatibility.

Do not modify frozen files without an explicit migration record and review. Never report logical masks as physical omission or payload-read reduction as runtime speedup. Large traces, checkpoints, caches and generated outputs do not belong in Git.

