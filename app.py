"""Chat window for the agent. Run: python app.py, then open http://localhost:5000"""
import json

from flask import Flask, Response, request, send_from_directory

from agent import MAX_STEPS, MODEL, run_agent

app = Flask(__name__, static_folder="static")


@app.get("/")
def index():
    resp = send_from_directory("static", "index.html")
    resp.headers["Cache-Control"] = "no-store"  # always serve the latest page
    return resp


@app.get("/config")
def config():
    return {"model": MODEL, "max_steps": MAX_STEPS}


@app.get("/run")
def run():
    topic = request.args.get("topic", "").strip()

    def stream():
        try:
            for event in run_agent(topic):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:  # e.g. LM Studio server not started
            yield f"data: {json.dumps({'type': 'fatal', 'content': str(e)})}\n\n"
        yield "data: {\"type\": \"done\"}\n\n"

    # Server-sent events: the page shows each step the moment it happens.
    return Response(stream(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    app.run(port=5000, debug=False, threaded=True)
