"""
server.py — Local web server for the NFL Knowledge Graph query interface.

Uses only Python standard library (no Flask required).
Wraps query_graph.py so you can query the graph from a browser.

Usage:
  python server.py                       # start on default port 5001
  python server.py --port 8080           # custom port
  python server.py --graph path.graphml  # custom graph file

Then open http://localhost:5001 in your browser.

Requirements (same as query_graph.py):
  pip install networkx anthropic
"""

import os
import sys
import json
import time
import argparse
import threading
import mimetypes
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

# Import query engine functions
from query_graph import (
    load_graph, build_indexes, find_entities_in_question,
    query_with_context, query_without_context, GRAPH_FILE
)

# Global state — loaded once on startup
_graph = None
_indexes = None
_api_key = None
_graph_stats = {}

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")


def init_engine(graph_path, api_key):
    """Load the graph and build indexes (called once at startup)."""
    global _graph, _indexes, _api_key, _graph_stats
    import query_graph

    _api_key = api_key

    print("Loading graph...")
    t0 = time.time()
    _graph = load_graph(graph_path)
    query_graph._GLOBAL_GRAPH = _graph
    load_time = time.time() - t0

    print("Building indexes...")
    _indexes = build_indexes(_graph)

    # Collect stats
    node_types = {}
    for n, data in _graph.nodes(data=True):
        ntype = data.get("type", "unknown")
        node_types[ntype] = node_types.get(ntype, 0) + 1

    edge_types = {}
    for u, v, data in _graph.edges(data=True):
        rel = data.get("relation", "unknown")
        edge_types[rel] = edge_types.get(rel, 0) + 1

    _graph_stats = {
        "total_nodes": _graph.number_of_nodes(),
        "total_edges": _graph.number_of_edges(),
        "node_types": node_types,
        "edge_types": edge_types,
        "player_names_indexed": len(_indexes["players_by_name"]),
        "teams_indexed": len(_indexes["teams"]),
        "load_time_seconds": round(load_time, 1),
    }

    print(f"Ready! {_graph_stats['total_nodes']:,} nodes, {_graph_stats['total_edges']:,} edges")
    print(f"Indexed: {_graph_stats['player_names_indexed']:,} player names, {_graph_stats['teams_indexed']} teams")


class RequestHandler(BaseHTTPRequestHandler):
    """Handle HTTP requests for the web interface."""

    def log_message(self, format, *args):
        """Custom log format — less noisy."""
        if "/api/" in str(args[0]):
            print(f"  API: {args[0]}")

    def _send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(body))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, filepath):
        try:
            with open(filepath, "rb") as f:
                content = f.read()
            mime, _ = mimetypes.guess_type(filepath)
            if mime is None:
                mime = "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", len(content))
            self.end_headers()
            self.wfile.write(content)
        except FileNotFoundError:
            self.send_error(404, "File not found")

    def _read_body(self):
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length)) if length else {}

    def do_OPTIONS(self):
        """Handle CORS preflight."""
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        path = urlparse(self.path).path

        # API: graph stats
        if path == "/api/stats":
            self._send_json(_graph_stats)
            return

        # Static files
        if path == "/" or path == "":
            path = "/index.html"

        filepath = os.path.join(WEB_DIR, path.lstrip("/"))
        filepath = os.path.realpath(filepath)

        # Security: only serve files from WEB_DIR
        if not filepath.startswith(os.path.realpath(WEB_DIR)):
            self.send_error(403, "Forbidden")
            return

        self._send_file(filepath)

    def do_POST(self):
        path = urlparse(self.path).path
        data = self._read_body()

        if path == "/api/query":
            self._handle_query(data)
        elif path == "/api/entities":
            self._handle_entities(data)
        else:
            self.send_error(404, "Not found")

    def _handle_query(self, data):
        question = data.get("question", "").strip()
        mode = data.get("mode", "compare")

        if not question:
            self._send_json({"error": "No question provided"}, 400)
            return

        result = {"question": question, "timestamp": time.time()}

        try:
            # Find entities for metadata
            entities = find_entities_in_question(question, _indexes)
            result["entities"] = {
                "players": [
                    {
                        "match": p.get("match", ""),
                        "resolved_name": p.get("resolved_name", p.get("match", "")),
                        "node_id": p.get("node_id", ""),
                        "position": p.get("position", ""),
                    }
                    for p in entities.get("players", [])
                ],
                "teams": [
                    {"match": t.get("match", ""), "node_id": t.get("node_id", "")}
                    for t in entities.get("teams", [])
                ],
            }

            # Run queries based on mode
            if mode in ("compare", "ckg"):
                t0 = time.time()
                ckg_answer = query_with_context(question, _graph, _indexes, _api_key)
                result["ckg"] = {
                    "answer": ckg_answer,
                    "time_seconds": round(time.time() - t0, 2),
                }

            if mode in ("compare", "baseline"):
                t0 = time.time()
                baseline_answer = query_without_context(question, _api_key)
                result["baseline"] = {
                    "answer": baseline_answer,
                    "time_seconds": round(time.time() - t0, 2),
                }

        except Exception as e:
            import traceback
            traceback.print_exc()
            result["error"] = str(e)
            self._send_json(result, 500)
            return

        self._send_json(result)

    def _handle_entities(self, data):
        question = data.get("question", "").strip()
        if not question:
            self._send_json({"error": "No question provided"}, 400)
            return

        entities = find_entities_in_question(question, _indexes)
        self._send_json({
            "players": [
                {
                    "match": p.get("match", ""),
                    "resolved_name": p.get("resolved_name", p.get("match", "")),
                    "node_id": p.get("node_id", ""),
                    "position": p.get("position", ""),
                }
                for p in entities.get("players", [])
            ],
            "teams": [
                {"match": t.get("match", ""), "node_id": t.get("node_id", "")}
                for t in entities.get("teams", [])
            ],
        })


class ThreadedHTTPServer(HTTPServer):
    """Handle requests in separate threads for concurrent API calls."""
    allow_reuse_address = True

    def process_request(self, request, client_address):
        thread = threading.Thread(target=self._handle, args=(request, client_address))
        thread.daemon = True
        thread.start()

    def _handle(self, request, client_address):
        try:
            self.finish_request(request, client_address)
        except Exception:
            self.handle_error(request, client_address)
        finally:
            self.shutdown_request(request)


def main():
    parser = argparse.ArgumentParser(description="NFL Knowledge Graph — Web Interface")
    parser.add_argument("--port", type=int, default=5001,
                        help="Port to serve on (default: 5001)")
    parser.add_argument("--graph", default=GRAPH_FILE,
                        help=f"Path to GraphML file (default: {GRAPH_FILE})")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Host to bind to (default: 127.0.0.1)")
    args = parser.parse_args()

    # Load API key
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
        if os.path.exists(env_path):
            with open(env_path) as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("ANTHROPIC_API_KEY"):
                        api_key = line.split("=", 1)[1].strip().strip('"')
    if not api_key:
        print("ERROR: Set ANTHROPIC_API_KEY in environment or .env file")
        sys.exit(1)

    # Initialize the graph engine
    init_engine(args.graph, api_key)

    # Start the server
    server = ThreadedHTTPServer((args.host, args.port), RequestHandler)
    print(f"\n{'='*50}")
    print(f"  NFL Knowledge Graph — Web Interface")
    print(f"  Open: http://{args.host}:{args.port}")
    print(f"  Press Ctrl+C to stop")
    print(f"{'='*50}\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()
