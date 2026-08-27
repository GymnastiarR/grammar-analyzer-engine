import unittest
import json
import sys
from pathlib import Path
from flask import Request
from werkzeug.test import EnvironBuilder

# Ensure src is in sys.path
src_path = str(Path(__file__).parent.parent / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from main import analyze_grammar


class TestMainEntryPoint(unittest.TestCase):
    def test_health_check_endpoint(self):
        """Test health check endpoint for liveness probe."""
        builder = EnvironBuilder(method="GET", query_string="action=health")
        req = Request(builder.get_environ())
        res, status, headers = analyze_grammar(req)
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "application/json; charset=utf-8")
        
        body = json.loads(res)
        self.assertEqual(body["status"], "healthy")
        self.assertIn("service", body)

    def test_unsupported_http_method(self):
        """Test that unsupported methods (PUT, DELETE) return 405 Method Not Allowed."""
        builder = EnvironBuilder(method="DELETE")
        req = Request(builder.get_environ())
        res, status, headers = analyze_grammar(req)
        self.assertEqual(status, 405)
        body = json.loads(res)
        self.assertEqual(body["status"], "error")
        self.assertEqual(body["error_code"], "METHOD_NOT_ALLOWED")

    def test_empty_payload_validation(self):
        """Test validation error when text is omitted or empty."""
        builder = EnvironBuilder(method="POST", data=json.dumps({}), content_type="application/json")
        req = Request(builder.get_environ())
        res, status, headers = analyze_grammar(req)
        self.assertEqual(status, 400)
        body = json.loads(res)
        self.assertEqual(body["status"], "error")
        self.assertEqual(body["error_code"], "BAD_REQUEST")

    def test_successful_backend_post_inference(self):
        """Test standard backend-to-backend JSON POST request."""
        payload = {"text": "The clever engineer fixes the server."}
        builder = EnvironBuilder(method="POST", data=json.dumps(payload), content_type="application/json")
        req = Request(builder.get_environ())
        res, status, headers = analyze_grammar(req)
        
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "application/json; charset=utf-8")
        
        body = json.loads(res)
        self.assertEqual(body["status"], "success")
        self.assertIn("meta", body)
        self.assertIn("data", body)
        self.assertEqual(len(body["data"]["sentences"]), 1)

    def test_successful_get_query_inference(self):
        """Test GET request with ?text= query parameter for quick integration testing."""
        builder = EnvironBuilder(method="GET", query_string="text=She+writes+code.")
        req = Request(builder.get_environ())
        res, status, headers = analyze_grammar(req)
        self.assertEqual(status, 200)
        body = json.loads(res)
        self.assertEqual(body["status"], "success")
        self.assertEqual(len(body["data"]["sentences"]), 1)


if __name__ == "__main__":
    unittest.main()
