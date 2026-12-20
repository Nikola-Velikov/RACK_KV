# RACK-KV

**Random-Access, Sequence-Aware KV-Cache Compression with Certified Attention Skipping**

[![PyPI](https://img.shields.io/pypi/v/rack-kv)](https://pypi.org/project/rack-kv/)
[![Python](https://img.shields.io/pypi/pyversions/rack-kv)](https://pypi.org/project/rack-kv/)
[Repository](https://github.com/Nikola-Velikov/RACK_KV) · [Documentation](https://github.com/Nikola-Velikov/RACK_KV/tree/main/website/content/docs) · [Issues](https://github.com/Nikola-Velikov/RACK_KV/issues) · [Scientific evidence](https://github.com/Nikola-Velikov/RACK_KV/blob/main/benchmarks/data/evidence.json)

RACK-KV is a scientific Python library for reducing the storage requirements of Transformer key–value (KV) caches while preserving independently addressable historical blocks. It also provides mathematically certified, query-dependent attention omission and research tools for evaluating physical payload omission under grouped-query attention (GQA).

Autoregressive Transformers cache keys and values so that earlier tokens do not have to be recomputed at every generation step. The cache grows with the number of retained tokens, layers, and KV heads. RACK-KV addresses two different costs: the bytes occupied by the historical cache and the work of accessing selected historical blocks. It does not shorten the input prompt, change the tokenizer, or permanently evict the original token sequence.

**Release status:** research alpha. The Hugging Face Llama integration implements **compression only**. Rigorous logical skipping and metadata-first GQA physical omission are explicit scientific interfaces, not an end-to-end certified acceleration mode inside `model.generate()`. This distinction is essential when interpreting the research results.

## Installation

Python **3.10 or later** is required; release classifiers cover Python 3.10–3.13. Use an isolated environment to avoid conflicts with other ML packages.

```bash
python -m venv .venv
```

Activate it using the command appropriate to your shell:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bat
:: Windows Command Prompt
.venv\Scripts\activate.bat
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Install or upgrade from the Python Package Index (PyPI):

```bash
python -m pip install --upgrade pip
python -m pip install --upgrade rack-kv
rack-kv doctor
```

Choose optional dependencies according to your intended use:

| Installation | Purpose |
| --- | --- |
| `python -m pip install rack-kv` | Block compression, serialization, numerical certificates, NumPy and MPFR backend. |
| `python -m pip install "rack-kv[transformers]"` | PyTorch and Hugging Face Llama integration, plus Safetensors and Requests. |
| `python -m pip install "rack-kv[benchmark]"` | Optional benchmark analysis dependencies: Pandas, psutil and PyYAML. |
| `python -m pip install "rack-kv[all]"` | All optional runtime dependencies. |
| `python -m pip install "rack-kv[all,test]"` | Runtime and development/test dependencies. |

The core package depends on NumPy and `gmpy2` (MPFR). A working rigorous backend is required for certified arithmetic; it is not replaced by ordinary floating-point heuristics. The Transformers extra declares PyTorch >=2.1 and Transformers >=4.44,<6; declared dependency compatibility is not a guarantee that every model, backend or release combination has been validated.

If a console script is not on PATH, use `python -m rack_kv.cli doctor` in the same environment. Model checkpoints are not included with the package.

## Quick start: independently decodable KV blocks

The core codec accepts finite, nonempty rank-2 NumPy arrays of keys and values with the same token count. Key and value dimensions may differ. The following self-contained example needs no model, tokenizer, GPU or remote service.

```python
import numpy as np
from rack_kv import CompressedBlock, encode_block

rng = np.random.default_rng(7)
keys = rng.normal(size=(8, 128))
values = rng.normal(size=(8, 128))

block = encode_block(keys, values, block_start=0, precision=256)
payload = block.serialize()
restored = CompressedBlock.deserialize(payload, key_dim=128, value_dim=128)
restored_keys, restored_values = restored.decode_block()

print("Serialized bytes:", len(payload))
print("Maximum key error:", np.max(np.abs(keys - restored_keys)))
print("Maximum value error:", np.max(np.abs(values - restored_values)))
```

The V1 codec uses a local first-token anchor, separate scales for keys and values, and signed INT8 residuals. Anchors and scales are stored in half precision. Reconstruction is lossy relative to the original arrays but an encoded block can be decoded without any preceding block. The metadata includes outward-safe information used by the spherical certificate.

### Index several blocks and decode one directly

```python
import numpy as np
from rack_kv import (
    encode_block,
    serialize_block_container,
    deserialize_block_container,
)

rng = np.random.default_rng(42)
blocks = [
    encode_block(rng.normal(size=(8, 128)),
                 rng.normal(size=(8, 128)),
                 block_start=start)
    for start in (0, 8, 16)
]
container = serialize_block_container(blocks)
loaded = deserialize_block_container(container.buffer)

# Decode block index 2 without decoding indices 0 or 1.
selected = loaded.deserialize_block(2)
keys, values = selected.decode_block()
print(keys.shape, values.shape)
```

The container indexes block offsets and lengths and records key/value dimensions. `payload_for_block(index)` exposes a bounded byte slice; `deserialize_block(index)` reconstructs the selected block object. Account for header/index bytes and metadata as well as payload when comparing representations. This in-memory container is distinct from the file-backed physical execution store.

## Hugging Face Transformers integration

Install the integration extra first:

```bash
python -m pip install "rack-kv[transformers]"
```

Given an available, supported Llama causal language model and its tokenizer, the following demonstrates actual text generation. Replace the model path with a local Llama checkpoint you are authorized to use. The example uses CPU by default; for larger checkpoints choose a suitable device and dtype and move the inputs to the model's device.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rack_kv import RACKKVConfig, optimize_model, restore_model

model_path = "/path/to/your/llama-checkpoint"
tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path, local_files_only=True
).eval()

optimize_model(model, config=RACKKVConfig(
    block_size=8,
    recent_window=16,
    certified=False,
    execution_mode="compression",
    omission="none",
))

inputs = tokenizer(
    "Explain why long-context Transformer inference uses a KV cache.",
    return_tensors="pt",
)
with torch.no_grad():
    output = model.generate(
        **inputs,
        max_new_tokens=32,
        do_sample=False,
    )

new_tokens = output[0, inputs["input_ids"].shape[1]:]
print(tokenizer.decode(new_tokens, skip_special_tokens=True))
restore_model(model)
```

`optimize_model` modifies the supplied model instance and returns it; `restore_model` restores its original generation method. The integration creates a RACK-KV cache for generation when the caller does not supply a cache. It compresses persistent historical KV tensors and reconstructs them for the stock attention kernel; it does not skip attention positions or promise reduced transient GPU memory, attention FLOPs, or generation latency.

For more direct cache inspection, `rack_kv.integrations.transformers.RACKKVCache` exposes the custom cache and its representation statistics. See the [API reference](https://github.com/Nikola-Velikov/RACK_KV/blob/main/website/content/docs/api-reference.mdx) and [integration tests](https://github.com/Nikola-Velikov/RACK_KV/blob/main/tests/test_transformers_integration.py). The verified adapter is for Llama; other model families are not claimed as supported.

### What can I configure?

| Parameter | Default | Meaning |
| --- | --- | --- |
| `block_size` | `8` | Tokens per completed historical block. |
| `recent_window` | `16` | Minimum uncompressed recent tail; partial historical blocks may remain in the exact staging tail. |
| `representation` | `"v1-int8"` | V1 first-token-anchor residual representation. |
| `anisotropic_rank` | `8` | Maximum directional rank for explicit research certification; not an HF skipping flag. |
| `epsilon` | `0.05` | Local omission-error tolerance for scientific execution. |
| `arithmetic_precision` | `256` | MPFR precision in bits. |
| `certified` | `False` | Selects certified execution when requested; unsupported by the compression-only adapter. |
| `execution_mode` | `"compression"` | Execution contract; certified/experimental modes require explicit scientific APIs. |
| `omission` | `"none"` | Logical/physical omission is not supported by the Llama generation adapter. |
| `gqa_unanimous` | `True` | Physical shared-payload omission requires complete mapped-head authorization. |

For a partial historical block, the exact staging tail may temporarily hold up to `recent_window + block_size - 1` entries. The reference codec encodes blocks on CPU. Larger block sizes amortize metadata but can reduce geometric tightness and retrieval granularity. Tolerance limits local output error, not the percentage of context removed.

## Scientific method

### Block-local representation and attention

For one query vector q, scaled dot-product attention assigns weights proportional to exp(qᵀkᵢ/√d), where d is the key dimension, and returns their weighted average of value vectors. An independently decoded historical block contains reconstructed vectors, so attention using the reconstructed cache must be distinguished from attention using the original cache.

The storage path retains an exact recent region and compresses independently indexed historical blocks. At query time the research certificate uses compact bounds on reconstructed keys and value norms. The spherical summary bounds the logit numerator by an anchor dot product plus the query norm times a residual radius. The anisotropic implementation further stores directional coefficient intervals and a rigorously bounded residual, tightening the query-dependent logit cap where the geometry permits it.

### Local skipping certificate

Let K be the retained reconstructed entries and S the proposed omitted entries. Let Z_K and Z_S be their nonnegative unnormalized softmax masses, N_S the weighted sum of omitted values, and o_K the retained attention output. The exact decomposition is

```text
o_full - o_K = (N_S - Z_S * o_K) / (Z_K + Z_S).
```

Given outward-safe bounds Z_K >= L_K > 0, Z_S <= U_S, ||v_i||₂ <= nu_S for omitted values, and ||o_K||₂ <= B_K, a sufficient local certificate is

```text
||o_full - o_K||₂ <= [U_S / (L_K + U_S)] * (nu_S + B_K).
```

The rigorous controller checks the accumulated omitted set against the specified tolerance, using directed-rounding MPFR arithmetic. FP64 screening may reject candidates but never authorizes omission. Uncertain or unsupported decisions retain required history. The scientific guarantee concerns the mathematical local attention output, not arbitrary downstream predictions or bit-identical floating-point execution.

### Compression error and grouped-query attention

A separate key/value reconstruction-error certificate bounds the difference between original and reconstructed attention. The triangle inequality composes the two guarantees:

```text
||o_exact - o_kept||₂ <= E_compression + E_skipping.
```

The components are bounded independently; a skipping tolerance is not automatically a bound on total compression-plus-skipping error.

Under GQA, several query heads share one physical KV head. A per-head logical decision does not by itself permit a payload to remain unread. The group certificate checks each mapped head's cumulative bound for a common omission set; complete unanimous authorization is required before the physical executor can omit a shared payload. Metadata reads and certificate computation still incur work.

## Research APIs: certify local attention without a model

This deterministic example uses the spherical reference certificate on one synthetic query. It is intentionally constructed so that a low-attention historical block can be considered for omission. The tolerance applies against attention over the fully reconstructed cache.

```python
import numpy as np
from rack_kv import encode_block, certify_progressive_skipping

query = np.array([1.0, 0.0])
historical = encode_block(
    np.array([[-10.0, 0.0], [-10.0, 0.1]]),
    np.array([[0.1, 0.2], [0.2, 0.1]]),
    block_start=0,
)
recent_keys = np.array([[10.0, 0.0]])
recent_values = np.array([[1.0, 0.0]])

result = certify_progressive_skipping(
    query=query,
    recent_keys=recent_keys,
    recent_values=recent_values,
    historical_blocks=[historical],
    tolerance=0.05,
    precision=256,
)
print("Certified:", result.certified)
print("Skipped block starts:", result.skipped_block_starts)
print("Upper error bound:", result.certificate_value_upper_float)
print("Attention output:", result.output_vector_approx)
```

Check the certificate result and its fallback fields before interpreting omissions. The printed approximate output is not itself an exact mathematical object. This logical example does not measure storage I/O or generation speed.

### Advanced research interfaces

| Module | Key interfaces and purpose |
| --- | --- |
| [`rack_kv.anisotropic`](https://github.com/Nikola-Velikov/RACK_KV/blob/main/rack_kv/anisotropic.py) | `build_anisotropic_summary`, `anisotropic_logit_upper_bound`, `execute_anisotropic_flat` — directional bounds and explicitly authorized logical execution. |
| [`rack_kv.compression_certificate`](https://github.com/Nikola-Velikov/RACK_KV/blob/main/rack_kv/compression_certificate.py) | `build_error_metadata`, `certify_compression`, `certify_compression_tight` — reconstruction error and tighter conservative local bounds. |
| [`rack_kv.gqa`](https://github.com/Nikola-Velikov/RACK_KV/blob/main/rack_kv/gqa.py) | `gqa_groups`, `certify_gqa_hierarchical_group` — shared regions, cumulative authorization and group-level bounds. |
| [`rack_kv.physical`](https://github.com/Nikola-Velikov/RACK_KV/blob/main/rack_kv/physical.py) | `KVPayloadStore.create/open`, `execute_physical_gqa`, `execute_logical_gqa` — indexed, file-backed payload access and accounting. |
| [`rack_kv.hierarchy`](https://github.com/Nikola-Velikov/RACK_KV/blob/main/rack_kv/hierarchy.py) | Multi-level metadata traversal; auxiliary research variant. |

The physical executor consumes authorization supplied by a scientific controller. Do not manually set its authorization flags to true or substitute a relevance heuristic for a rigorous proof. The file-backed store exposes metadata and byte/decode counters separately. Advanced interfaces are research APIs and may evolve independently of the stable facade.

## Results and evidence

The following results have distinct evaluation scopes. They are reported for the project's Llama-3.1-8B research evaluations and are not performance promises for the Python package on arbitrary workloads.

| Scientific result | Value | Evidence scope |
| --- | ---: | --- |
| Mean serialized KV volume | 91.8 → 56.2 kB (38.8% reduction) | Representative local-attention storage comparison. |
| Mean local attention-output L2 error | 0.00229 | Same representative storage/accuracy comparison. |
| Certified logical block decisions | 14 → 902 (6,950 skipped tokens) | Rank-8 versus spherical geometry, 330 frozen attention cases; zero observed bound violations. |
| Mean rigorous compression bound | 0.7322 → 0.4978 (32% tighter) | Compression-certificate ablation; zero observed bound violations. |
| Normalized avoided block-decode work | 34.78% | Updated presentation at tolerance 0.10; derived from the reported 21.7× improvement. |
| Reported total execution-time reduction | 23.14% | Presentation-reported timing; not a benchmark of the public HF adapter. |
| Certified Top-1 agreement with Full KV | 99.0% | Separate, controlled teacher-forced full-depth evaluation across 32 layers and two 128-token input types. |

The normalized 34.78% figure represents the equivalent of 2,170 avoided decodes at a reference volume of 6,240 (2,170 / 6,240); it is not a directly counted 2,170-block result from the updated run. The earlier completed physical subset recorded 100 avoided decodes out of 6,240 and distinct payload-byte counters. The updated presentation does not provide direct byte counters or raw timing runs for independent reproduction. The prior 480/880 completed-group scope must not be conflated with the normalized updated figure.

Stored bytes, logical omissions, physical payload reads, decoded blocks, runtime and model prediction agreement are different quantities. Top-1 agreement denotes agreement with the Full KV model's most probable token, not ground-truth accuracy or a formal guarantee for arbitrary full-model generation.

For provenance, exact reported numbers and scope labels, consult the [machine-readable evidence](https://github.com/Nikola-Velikov/RACK_KV/blob/main/benchmarks/data/evidence.json), [research-to-product audit](https://github.com/Nikola-Velikov/RACK_KV/blob/main/docs/software_audit.md), and [paper source](https://github.com/Nikola-Velikov/RACK_KV/tree/main/paper/rack_kv_paper).

## Command-line interface

| Command | Purpose |
| --- | --- |
| `rack-kv --version` | Installed library version. |
| `rack-kv info` | Package and execution-contract information. |
| `rack-kv info --json` | Machine-readable package information. |
| `rack-kv doctor` | Dependency discovery and installation diagnostics. |
| `rack-kv doctor --json` | JSON dependency checks. |
| `rack-kv demo` | Deterministic, model-free codec demonstration. |
| `rack-kv benchmark` | Prints the repository benchmark entry point; does not execute a model benchmark. |

`doctor` checks whether dependencies can be discovered; it is not a substitute for actually importing and testing a model environment.

## Reproducibility and development

Clone the source repository and install development dependencies:

```bash
git clone https://github.com/Nikola-Velikov/RACK_KV.git
cd RACK_KV
python -m pip install -e ".[all,test]"
python -m pytest -q
python -m experiments.reproduce_v1 --help
python -m experiments.run_physical_smoke
```

The model-free physical smoke test validates the storage execution path with predetermined eligibility; it does not independently establish a model-derived certificate. Full research experiments may require additional pinned checkpoints, traces, prompts, and hardware resources not included in the PyPI distribution. No benchmark runners implicitly download model assets through the CLI.

To validate a source distribution and wheel:

```bash
python -m pip install --upgrade build twine
python -m build
python -m twine check dist/*
```

See the [contribution guide](https://github.com/Nikola-Velikov/RACK_KV/blob/main/CONTRIBUTING.md) and [software audit](https://github.com/Nikola-Velikov/RACK_KV/blob/main/docs/software_audit.md). The scientific source freeze protects the original codec and certificate algorithms.

## Troubleshooting

- **Package not found after installing:** verify the active environment with `python -m pip show rack-kv`. The distribution is named `rack-kv`; its import is `rack_kv`.
- **Missing MPFR backend:** check `python -m pip show gmpy2` and install the core package in a compatible environment. Do not substitute FP64 arithmetic for rigorous authorization.
- **Unsupported model or configuration:** use a supported Llama model and compression-only mode for `optimize_model`. For certified research, use the explicit certificate and execution modules.
- **Unexpected peak memory or runtime:** persistent serialized representation savings do not imply smaller transient reconstructed tensors or faster stock attention. Compare the same workloads, hardware and metrics.
- **Model weights unavailable:** acquire the checkpoint separately and comply with its access and license conditions.

## Citation, licensing and support

If you use RACK-KV in research, cite Nikola Vladimirov Velikov and *RACK-KV: Random-Access, Sequence-Aware Compression with Certified Attention Skipping*. Versioned citation metadata is provided in [CITATION.cff](https://github.com/Nikola-Velikov/RACK_KV/blob/main/CITATION.cff).

The repository currently has no selected project license; availability on PyPI does not grant a general redistribution license. See [LICENSE-STATUS.md](https://github.com/Nikola-Velikov/RACK_KV/blob/main/LICENSE-STATUS.md) and [SECURITY.md](https://github.com/Nikola-Velikov/RACK_KV/blob/main/SECURITY.md). For problems, feedback or research collaboration, use the [GitHub issue tracker](https://github.com/Nikola-Velikov/RACK_KV/issues).
