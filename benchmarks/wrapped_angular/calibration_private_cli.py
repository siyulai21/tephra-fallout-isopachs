"""Protect the prospective seal from numerical comparisons in CLI diagnostics.

The verified status table or digest is printed separately on success. Internal
Python verifiers remain available for diagnosis using manufactured inputs.
"""

from contextlib import redirect_stderr, redirect_stdout
import os


def private_call(parser, operation, /, *args, **kwargs):
    """Return only the checked result. Never echo warnings or exception payloads."""
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            return operation(*args, **kwargs)
    except (Exception, SystemExit, KeyboardInterrupt) as exc:
        # Keep categories useful for recovery without echoing paths, values or traceback.
        category = ("interrupted" if isinstance(exc, KeyboardInterrupt) else
                    "storage or path error" if isinstance(exc, OSError) else
                    "numerical check failed" if isinstance(exc, (AssertionError, ArithmeticError)) else
                    "verification failed")
        parser.error(f"Private checkpoint {category}. Preserve inputs, reject partial output "
                     "and diagnose on manufactured cases.")
