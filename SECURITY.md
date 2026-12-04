# Security policy

Do not open a public issue for a vulnerability that could affect users, model artifacts or release infrastructure. Contact the repository owner privately through GitHub's configured security reporting channel. Include affected versions, reproduction steps and impact.

Treat model files, payload containers and benchmark artifacts as untrusted input. Never load pickled model data from an unverified source. Release workflows use PyPI Trusted Publishing and must not store API tokens in the repository.

The numerical certificate is a correctness mechanism, not a sandbox. A certificate failure must retain the block; it must never become an allow/omit state.

