# RACK-KV

RACK-KV is a scientific Python library for **random-access, sequence-aware KV-cache compression** and **rigorously certified local attention skipping**. Historical cache entries are encoded as independently decodable blocks; an exact recent window remains untouched. Optional geometric certificates can authorize query-dependent omission without allowing ordinary floating-point heuristics to make safety decisions.

> Status: `0.2.0` alpha. The public Llama integration is verified for compression-only execution. Certified logical skipping and GQA-aware physical payload omission are available as explicit scientific APIs and experiment controllers, but are not yet wired into Hugging Face `generate()` as an end-to-end accelerator.

## Install

Install the published package from PyPI:

```bash
pip install rack-kv
```

For the optional PyTorch and Hugging Face integration, install the Transformers extra:

```bash
pip install "rack-kv[transformers]"
```

## Quick start

Assuming `model` is an already-loaded supported Hugging Face Llama model and `inputs` contains tokenized inputs:

```python
from rack_kv import RACKKVConfig, optimize_model

config = RACKKVConfig(
    block_size=8,
    recent_window=16,
    certified=False,  # verified HF adapter is compression-only
)
model = optimize_model(model, config=config)
output = model.generate(**inputs, max_new_tokens=32)
```

For rigorous research execution, use `certify_progressive_skipping`, the anisotropic certificate functions, and `KVPayloadStore` explicitly. Unsupported certified adapter modes fail with an error; they never fall back to approximate arithmetic.

## Scientific contract

- Every historical block is independently decodable.
- The configured recent window is stored exactly.
- FP64 filtering may reject work but never authorizes a certified omission.
- Authorization uses outward-directed MPFR arithmetic through `gmpy2`.
- Cumulative omission error is budgeted, and uncertainty fails closed.
- A shared GQA payload is physically eligible only when every mapped query head authorizes the same region.
- Compression and skipping error are bounded independently and composed by the triangle inequality.
- The theorem controls one local attention output. Downstream model quality is a separate empirical question.

## Evidence boundary

The strongest completed flat replay contains 330 cases. Rank-8 anisotropic execution produced 902 block decisions covering 6,950 tokens with zero observed theorem violations. The updated BAN presentation verifies a new physical experiment at skipping tolerance 0.10: a 21.7× improvement in avoided-decode share, equivalent after normalization to 2,170 avoided decodes out of 6,240, or 34.78% less compressed-block reading and decoding. It also reports 23.14% lower total execution time and 99.0% certified Top-1 agreement with Full KV in the evaluated full-depth positions. The earlier 1.6026% subset at tolerance 0.05 remains recorded as a separate historical scope.

See [`benchmarks/data/evidence.json`](benchmarks/data/evidence.json) for machine-readable values and scope labels.

## Commands

```bash
rack-kv info
rack-kv doctor
rack-kv demo
rack-kv benchmark
```

## Repository map

- `rack_kv/` — stable API, rigorous reference arithmetic, codecs, certificates, GQA and payload execution.
- `tests/` — unit, adversarial numerical, integration and freeze-invariant tests.
- `experiments/` — reproducible research runners; model assets are never downloaded implicitly by the CLI.
- `benchmarks/data/` — derived, provenance-labeled website data.
- `website/` — Next.js/TypeScript documentation and interactive scientific tools.
- `paper/rack_kv_paper/` — paper source and complete local skipping proof.

## Development

```bash
python -m pip install -e ".[all,test]"
python -m pytest -q
python -m build
cd website
npm ci
npm run build
```

Read [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and the [license status](LICENSE-STATUS.md) before redistribution. Package releases and website publication remain explicit owner-controlled actions.

## Citation

Citation metadata is available in [CITATION.cff](CITATION.cff). The canonical source repository is <https://github.com/Nikola-Velikov/RACK_KV>.
