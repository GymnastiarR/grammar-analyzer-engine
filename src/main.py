import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import functions_framework
from flask import Request

# Pastikan direktori 'src' ada di sys.path agar import lokal berjalan mulus
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from core import HierarchicalGrammarAnalyzer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("grammar-analyzer-backend")

# =====================================================================
# GLOBAL SINGLETON INSTANCE (Model Caching untuk Cloud Functions/Run)
# =====================================================================
DEFAULT_SPACY_MODEL = os.getenv("SPACY_MODEL", "en_core_web_sm")
USE_BENEPAR = os.getenv("USE_BENEPAR", "false").lower() in ("true", "1", "yes")

_analyzer_instance: Optional[HierarchicalGrammarAnalyzer] = None


def get_analyzer(
    spacy_model: str = DEFAULT_SPACY_MODEL,
    use_benepar: bool = USE_BENEPAR,
) -> HierarchicalGrammarAnalyzer:
    """Mengambil atau menginisialisasi singleton analyzer."""
    global _analyzer_instance
    if _analyzer_instance is None:
        logger.info(
            f"Memuat HierarchicalGrammarAnalyzer (model: {spacy_model}, benepar: {use_benepar})..."
        )
        _analyzer_instance = HierarchicalGrammarAnalyzer(
            spacy_model=spacy_model, use_benepar=use_benepar
        )
        logger.info("HierarchicalGrammarAnalyzer siap melayani request.")
    return _analyzer_instance


# Header standar respons JSON untuk komunikasi Backend-to-Backend
RESPONSE_HEADERS = {
    "Content-Type": "application/json; charset=utf-8",
}


# =====================================================================
# GOOGLE FUNCTIONS FRAMEWORK ENTRY POINT (Backend-to-Backend)
# =====================================================================
@functions_framework.http
def analyze_grammar(request: Request) -> Tuple[Any, int, Dict[str, str]]:
    """HTTP Cloud Function entry point untuk analisis tata bahasa (Backend-to-Backend).

    Args:
        request (flask.Request): Objek request dari caller service.

    Returns:
        Tuple[Response, int, dict]: Response JSON string, HTTP status code, dan Headers.
    """
    # 1. Endpoint Health Check untuk monitoring / Kubernetes / Cloud Run
    if (
        request.path in ("/health", "/ping")
        or request.args.get("action") == "health"
    ):
        health_payload = {
            "status": "healthy",
            "service": "grammar-analyzer",
            "default_model": DEFAULT_SPACY_MODEL,
            "benepar_enabled": USE_BENEPAR,
        }
        return (json.dumps(health_payload), 200, RESPONSE_HEADERS)

    # 2. Batasi hanya metode HTTP POST (dan GET untuk testing cepat)
    if request.method not in ("POST", "GET"):
        error_response = {
            "status": "error",
            "error_code": "METHOD_NOT_ALLOWED",
            "message": f"Metode HTTP '{request.method}' tidak didukung. Gunakan POST.",
        }
        return (json.dumps(error_response), 405, RESPONSE_HEADERS)

    # 3. Ekstraksi Payload JSON
    text: Optional[str] = None
    spacy_model: str = DEFAULT_SPACY_MODEL
    use_benepar: bool = USE_BENEPAR

    if request.method == "POST":
        request_json = request.get_json(silent=True)
        if request_json is not None and isinstance(request_json, dict):
            text = request_json.get("text")
            spacy_model = request_json.get("spacy_model", DEFAULT_SPACY_MODEL)
            use_benepar = request_json.get("use_benepar", USE_BENEPAR)
        else:
            # Fallback raw text body jika dikirim sebagai text/plain
            raw_text = request.get_data(as_text=True)
            if raw_text:
                text = raw_text

    elif request.method == "GET":
        text = request.args.get("text")
        spacy_model = request.args.get("spacy_model", DEFAULT_SPACY_MODEL)
        if "use_benepar" in request.args:
            use_benepar = request.args.get("use_benepar", "").lower() in (
                "true",
                "1",
                "yes",
            )

    # 4. Validasi Input
    if not text or not text.strip():
        error_response = {
            "status": "error",
            "error_code": "BAD_REQUEST",
            "message": "Field 'text' wajib diisi dalam JSON payload.",
            "example_request": {
                "text": "The clever engineer fixes the server in the data center."
            },
        }
        return (
            json.dumps(error_response, ensure_ascii=False),
            400,
            RESPONSE_HEADERS,
        )

    # 5. Eksekusi Inferensi Grammar
    try:
        start_time = time.time()
        analyzer = get_analyzer(
            spacy_model=spacy_model, use_benepar=use_benepar
        )

        analysis_result = analyzer.analyze(text.strip())
        elapsed_ms = round((time.time() - start_time) * 1000, 2)

        response_payload = {
            "status": "success",
            "meta": {
                "execution_time_ms": elapsed_ms,
                "spacy_model": analyzer.spacy_model_name,
                "benepar_enabled": analyzer.use_benepar,
            },
            "data": analysis_result,
        }

        return (
            json.dumps(response_payload, indent=2, ensure_ascii=False),
            200,
            RESPONSE_HEADERS,
        )

    except Exception as exc:
        logger.exception(f"Error saat inferensi grammar: {exc}")
        error_response = {
            "status": "error",
            "error_code": "INTERNAL_SERVER_ERROR",
            "message": f"Terjadi kesalahan pada server saat memproses inferensi: {str(exc)}",
        }
        return (
            json.dumps(error_response, ensure_ascii=False),
            500,
            RESPONSE_HEADERS,
        )


# =====================================================================
# RUN DIRECTLY FOR LOCAL DEBUGGING
# =====================================================================
if __name__ == "__main__":
    from flask import Flask
    from flask import request as flask_req

    app = Flask(__name__)

    @app.route("/", methods=["GET", "POST"])
    @app.route("/analyze", methods=["GET", "POST"])
    @app.route("/health", methods=["GET"])
    def local_endpoint():
        return analyze_grammar(flask_req)

    print(
        "\n[INFO] Menjalankan backend server untuk pengujian di"
        " http://localhost:8080"
    )
    print(
        "[INFO] Kirim POST request dengan JSON body: {'text': '...'}\n"
    )
    app.run(host="0.0.0.0", port=8080, debug=False)

