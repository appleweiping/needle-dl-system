"""Local no-op stub for the course's `mugrade` online-autograder client.

The official test files `import mugrade` at module load time, but only use it
inside `submit_*()` functions that upload answers to the CMU autograder.
`pytest` collects only `test_*` functions, so `submit()` is never called during
local verification. This stub simply makes the import succeed offline.
"""


def submit(*args, **kwargs):  # pragma: no cover - never exercised by pytest
    raise RuntimeError(
        "mugrade.submit() is a no-op stub for offline local testing. "
        "Online submission to the CMU autograder is not available here."
    )
