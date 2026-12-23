"""Simple web UI for retrieval-lab."""

import json
from http.server import HTTPServer, SimpleHTTPRequestHandler


class RetrievalLabHandler(SimpleHTTPRequestHandler):
    """Serve the web UI and handle API requests."""

    def do_GET(self) -> None:
        if self.path == "/api/status":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "ok", "version": "0.1.0"}).encode())
        else:
            super().do_GET()

    def do_POST(self) -> None:
        if self.path == "/api/query":
            content_length = int(self.headers["Content-Length"])
            body = self.rfile.read(content_length)
            data = json.loads(body)

            # Placeholder - would integrate with actual retriever
            response = {
                "query": data.get("query", ""),
                "results": [],
                "message": "Use the CLI to query an indexed collection.",
            }

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())
        else:
            self.send_response(404)
            self.end_headers()


def run_server(port: int = 8000) -> None:
    """Run the web UI server."""
    server = HTTPServer(("localhost", port), RetrievalLabHandler)
    print(f"retrieval-lab web UI running on http://localhost:{port}")
    print("Press Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.server_close()


if __name__ == "__main__":
    run_server()
