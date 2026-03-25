"""Flask server for the Impossibl news intelligence demo."""

import json
import queue
import threading
import traceback

from flask import Flask, Response, jsonify, request, send_from_directory

app = Flask(__name__, static_folder="static")

_state = {
    "running": False,
    "results": None,
    "analysis": None,
    "error": None,
}
_event_queue: queue.Queue = queue.Queue()


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/status")
def status():
    return jsonify({
        "running": _state["running"],
        "has_results": _state["results"] is not None,
    })


@app.route("/api/results")
def results():
    if _state["results"] is None:
        return jsonify({"error": "No results yet"}), 404
    return jsonify({
        "results": _state["results"],
        "analysis": _state["analysis"],
    })


@app.route("/api/run", methods=["POST"])
def run():
    if _state["running"]:
        return jsonify({"error": "Pipeline already running"}), 409

    _state["running"] = True
    _state["error"] = None

    # Drain stale events
    while not _event_queue.empty():
        try:
            _event_queue.get_nowait()
        except queue.Empty:
            break

    threading.Thread(target=_pipeline_thread, daemon=True).start()
    return jsonify({"status": "started"})


@app.route("/api/stream")
def stream():
    """Server-Sent Events endpoint — streams pipeline progress to the browser."""

    def generate():
        while True:
            try:
                event = _event_queue.get(timeout=30)
                yield f"data: {json.dumps(event)}\n\n"
                if event.get("type") in ("complete", "error"):
                    break
            except queue.Empty:
                yield 'data: {"type":"ping"}\n\n'

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ── Pipeline thread ────────────────────────────────────────────────────────────

def _pipeline_thread():
    try:
        from main import run_pipeline
        results, analysis = run_pipeline(progress_cb=_event_queue.put)
        _state["results"] = results
        _state["analysis"] = analysis
    except Exception as exc:
        _event_queue.put({
            "type": "error",
            "message": str(exc),
            "traceback": traceback.format_exc(),
        })
    finally:
        _state["running"] = False


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Starting Impossibl server at http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
