"""The status and results dashboard (design doc, section 5.1).

``server.py`` is the read-only backend; ``web/`` is the React frontend, built to ``web/dist/``, which the
backend serves. Run it from ``qwen4/``::

    uv run python -m dashboard.server            # http://<mac>:8790
"""
