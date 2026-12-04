"""Repository-level test gates for deliberately undistributed research artifacts."""
from __future__ import annotations

from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent
MEMORY_INTENSIVE_STAGE2B_TESTS = (
    "test_aggregated_checkpoint_matches_in_memory_reference",
    "test_interrupted_run_resumes_without_recomputing_completed_cases",
)
MEMORY_INTENSIVE_STAGE4_TESTS = (
    "test_completed_cases_reuse_checkpoints_without_rebuilding_context",
    "test_resume_matches_uninterrupted_benchmark",
)


def pytest_runtest_setup(item):
    """Re-evaluate RAM immediately before tests with explicit free-RAM floors."""
    stage2b = any(name in item.nodeid for name in MEMORY_INTENSIVE_STAGE2B_TESTS)
    stage4 = any(name in item.nodeid for name in MEMORY_INTENSIVE_STAGE4_TESTS)
    if not stage2b and not stage4:
        return
    try:
        import psutil
    except ImportError:
        return
    available = psutil.virtual_memory().available
    if stage2b and available < 1024 ** 3:
        pytest.skip("Stage-2B aggregate test requires at least 1 GiB available RAM")
    if stage4 and available < 2 * 1024 ** 3:
        pytest.skip("Stage-4 checkpoint benchmark enforces a 2 GiB free-RAM floor")


def pytest_collection_modifyitems(items):
    requirements = {
        "test_full_model_storage_scopes_are_not_mixed": ROOT / ".tmp/stage5_quality_final/stage5_quality_final_results.json",
        "test_stage4_artifacts_hash_check_is_stable": ROOT / ".tmp/stage4_baselines_full_review.zip",
    }
    for item in items:
        if any(
            name in item.nodeid
            for name in MEMORY_INTENSIVE_STAGE2B_TESTS
        ):
            try:
                import psutil
                if psutil.virtual_memory().available < 1024 ** 3:
                    item.add_marker(pytest.mark.skip(reason="Stage-2B aggregate test requires at least 1 GiB available RAM"))
                    continue
            except ImportError:
                pass
        if "tests/test_stage2_integration.py" in item.nodeid.replace("\\", "/"):
            artifact = ROOT / ".tmp/llama31_capture/llama31_layer0_trace.safetensors"
            if not artifact.exists():
                item.add_marker(pytest.mark.skip(reason=f"external captured trace is not distributed: {artifact.relative_to(ROOT)}"))
                continue
        for test_name, artifact in requirements.items():
            if test_name in item.nodeid and not artifact.exists():
                item.add_marker(pytest.mark.skip(reason=f"external frozen artifact is not distributed: {artifact.relative_to(ROOT)}"))
