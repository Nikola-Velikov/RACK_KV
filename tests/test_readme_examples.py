"""Keep model-free README examples executable as part of normal CI."""
from pathlib import Path
import re

import pytest

README = Path(__file__).resolve().parents[1] / "README.md"


def test_readme_python_examples_have_valid_syntax():
    snippets = re.findall(r"```python\n(.*?)\n```", README.read_text(encoding="utf-8"), re.S)
    assert len(snippets) >= 4
    for i, snippet in enumerate(snippets, 1):
        compile(snippet, f"README example {i}", "exec")


@pytest.mark.parametrize("heading", [
    "## Quick start: independently decodable KV blocks",
    "### Index several blocks and decode one directly",
    "## Research APIs: certify local attention without a model",
])
def test_model_free_readme_examples(heading):
    section = README.read_text(encoding="utf-8").split(heading, 1)[1]
    code = re.search(r"```python\n(.*?)\n```", section, re.S).group(1)
    exec(compile(code, heading, "exec"), {"__name__": "__main__"})
