"""
Local demo server: 
Serves frontend/ and passes POST /api/* to api.handler, like CloudFront + Lambda will.

Usage:  python serve.py http://127.0.0.1:8765 (real password, Bedrock, Secrets Manager)
        open http://127.0.0.1:8765/?mock   # for the canned-response page instead
"""
import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from api import handler, get_retriever


class DemoHandler(SimpleHTTPRequestHandler):
    def do_POST(self):
        if not self.path.startswith("/api/"):
            self.send_error(404)
            return
        length = int(self.headers.get("content-length") or 0)
        event = {"rawPath": self.path.split("?")[0],
                 "requestContext": {"http": {"method": "POST", "path": self.path}},
                 "headers": dict(self.headers.items()),
                 "body": self.rfile.read(length).decode(), "isBase64Encoded": False}
        res = handler(event)
        body = res["body"].encode()
        self.send_response(res["statusCode"])

        for k, v in res["headers"].items():
            self.send_header(k, v)
        
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    print("Loading index...")
    get_retriever()  # load once up front, like a Lambda cold start
    serve = functools.partial(DemoHandler, directory="frontend")
    print(f"Demo at http://127.0.0.1:{args.port}")
    ThreadingHTTPServer(("127.0.0.1", args.port), serve).serve_forever()


if __name__ == "__main__":
    main()
