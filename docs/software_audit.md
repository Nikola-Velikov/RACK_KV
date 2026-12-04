# Research-to-product audit

## Verified core

- V1 first-token-anchor INT8 codec and independent container indexing.
- Exact recent-window partition used by the research runners.
- Spherical certificate with 256-bit outward-directed MPFR arithmetic.
- FP64 reject-only filtering, progressive tolerance accounting and fail-closed behavior.
- Llama-3.1 trace capture/replay at the pinned research revision.

These sources remain protected by `configs/rack_kv_v1.lock.json`. The 0.2 facade change is recorded separately and changes no scientific arithmetic.

## Implemented experimental components

- Rank-4/rank-8 anisotropic summaries and active flat execution.
- Rigorous compression-error metadata and combined local bound.
- Hierarchical candidate traversal.
- GQA group authorization with per-head cumulative budgets.
- File-backed metadata-first payload store and pre-read physical omission.

Flat rank-8 and the combined certificate have complete 330-case replays. Hierarchy evidence covers 20 cases and avoided no leaf checks. The earlier physical result is a 480/880-group subset; the updated presentation adds a verified experiment at tolerance 0.10.

## Product integration status

The public Hugging Face adapter uses actual `transformers.Cache` updates on Llama models and stores historical KV states with the verified V1 block codec. It reconstructs blocks before the stock attention kernel. It is a real compression integration, but it does not reduce stock attention operations or claim physical omission. Mistral and Qwen are not claimed as supported.

## Updated presentation evidence

`RACK-KV_BAN13_with_notes.pptx` is now an authoritative research source (SHA-256 `3bf478c5a3b3ff4a2677b43320d9265c6876b90640ecf3bf31f24503ad026ae4`). It verifies the 34.78% result as a normalized equivalent: the new experiment reports a 21.7× higher avoided-decode share, corresponding to 2,170 avoided decodes at the earlier 6,240-decode reference volume. The presentation also reports 23.14% lower total execution time and 99.0% certified Top-1 agreement in the full-depth evaluation. These quantities remain scope-separated from the earlier 1.6026% physical subset.

