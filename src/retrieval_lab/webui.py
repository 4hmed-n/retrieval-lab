"""Simple web UI for retrieval-lab."""

from http.server import HTTPServer, SimpleHTTPRequestHandler
import json
from pathlib import Path


class RetrievalLabHandler(SimpleHTTPRequestHandler):
    """Serve the web UI and handle API requests."""

    def do_GET(self):
        if self.path == '/api/status':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({'status': 'ok', 'version': '0.1.0'}).encode())
        else:
            super().do_GET()

    def do_POST(self):
        if self.path == '/api/query':
            content_length = int(self.headers['Content-Length'])
            body = self.rfile.read(content_length)
            data = json.loads(body)

            # Placeholder - would integrate with actual retriever
            response = {
                'query': data.get('query', ''),
                'results': [],
                'message': 'Web UI placeholder - integrate with retrieval-lab CLI for full functionality'
            }

            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())
        else:
            self.send_response(404)
            self.end_headers()


def run_server(port: int = 8000):
    """Run the web UI server."""
    server = HTTPServer(('localhost', port), RetrievalLabHandler)
    print(f"retrieval-lab web UI running on http://localhost:{port}")
    print("Press Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.server_close()


if __name__ == '__main__':
    run_server()
