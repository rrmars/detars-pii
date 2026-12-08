"""Serve only static browser-detector assets; no inference endpoint."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class StaticHandler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, '.mjs': 'text/javascript', '.wasm': 'application/wasm'}

    def end_headers(self):
        # Workers use the header from their own script response, not the page's meta tag.
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; connect-src 'self'; object-src 'none'; form-action 'none'; base-uri 'none'; worker-src 'self'")
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        super().end_headers()

    def list_directory(self, path):
        self.send_error(404)

    def log_message(self, _format, *args):
        pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bind', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--directory', type=Path, default=Path(__file__).resolve().parent / 'site')
    opts = parser.parse_args()
    if not (opts.directory / 'index.html').is_file():
        parser.error('Run prepare.py before serving the site.')
    with ThreadingHTTPServer((opts.bind, opts.port), partial(StaticHandler, directory=opts.directory)) as server:
        server.serve_forever()
