"""Loaded by every Python process of the demo (demo/run.py puts it on PYTHONPATH).

SeaweedFS, the demo's storage, answers ``Expect: 100-continue`` in a way that
botocore reads as an empty reply, and the upload then waits for ever. Uploads
here are small and local, so the header is simply not sent.
"""

try:
    from botocore import handlers

    handlers.add_expect_header.__code__ = (lambda model, params, **kwargs: None).__code__
except ImportError:
    pass
