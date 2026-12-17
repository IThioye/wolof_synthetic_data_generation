"""Flask API for twenty-sentence Oolel-assisted batch review."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from .annotation_core import AnnotationService
from .oolel_batch_review import OolelBatchReviewService


@lru_cache(maxsize=1)
def get_service() -> OolelBatchReviewService:
    memory_path = os.environ.get("PFE_OOLEL_TOKEN_MEMORY_PATH", "").strip()
    if not memory_path:
        raise RuntimeError("PFE_OOLEL_TOKEN_MEMORY_PATH is not configured")
    return OolelBatchReviewService(AnnotationService(), Path(memory_path))


def create_app(service: OolelBatchReviewService | None = None) -> Flask:
    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False

    def active_service() -> OolelBatchReviewService:
        return service if service is not None else get_service()

    @app.get("/")
    def index():
        return render_template("oolel_batch_annotation.html")

    @app.get("/api/progress")
    def progress():
        return jsonify(active_service().progress())

    @app.get("/api/batch")
    def batch():
        try:
            after = int(request.args.get("after", -1))
            size = int(request.args.get("size", 20))
            records = active_service().next_batch(after=after, size=size)
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(
            {
                "records": records,
                "progress": active_service().progress(),
            }
        )

    @app.post("/api/batch")
    def save_batch():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
            return jsonify({"error": "Expected a JSON object containing an items list"}), 400
        try:
            result = active_service().save_batch(payload["items"])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"ok": True, **result})

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=False, threaded=True)
