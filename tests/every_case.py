"""Many cases in one test.

``@every(names, values)`` is written like ``pytest.mark.parametrize`` and runs the
same cases, but as one test: for cases that take milliseconds, where a test each costs
more than what it checks.  All of them run; the test then fails naming each case that
did.  Cases of a second or more stay with ``parametrize``, which spreads them over the
workers, and so do tests that need a fixture of their own for each case.
"""

from __future__ import annotations

import functools
import inspect
import traceback


def _said(value) -> str:
    text = value if isinstance(value, str) else getattr(value, "__name__", None) or repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def every(names, values, ids=None):
    names = [n.strip() for n in names.split(",")] if isinstance(names, str) else list(names)
    cases = [(v,) if len(names) == 1 else tuple(v) for v in values]
    if not cases or any(len(c) != len(names) for c in cases):
        raise ValueError(f"{names} needs cases of {len(names)}")
    if ids is None:
        labels = [", ".join(_said(v) for v in case) for case in cases]
    else:
        labels = [str(ids(*case)) for case in cases] if callable(ids) else list(ids)

    def over(test):
        @functools.wraps(test)
        def run(**fixtures):
            failed = []
            for label, case in zip(labels, cases, strict=True):
                try:
                    test(**fixtures, **dict(zip(names, case)))
                except Exception as error:   # noqa: BLE001 - the other cases still run
                    line = traceback.extract_tb(error.__traceback__)[-1]
                    where = f"{type(error).__name__} at {line.filename}:{line.lineno}"
                    failed.append((f"[{label}] {where}\n{error}", error))
            if failed:
                raise AssertionError(f"{len(failed)} of {len(cases)} cases failed\n" + "\n".join(
                    text for text, _ in failed)) from failed[0][1]

        signature = inspect.signature(test)
        run.__signature__ = signature.replace(parameters=[
            p for n, p in signature.parameters.items() if n not in names])
        del run.__wrapped__                  # pytest would read the first one's arguments
        return run
    return over
