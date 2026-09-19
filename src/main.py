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

try:
    from core import HierarchicalGrammarAnalyzer, DEFAULT_MODEL_DIR
except ImportError:
    from src.core import HierarchicalGrammarAnalyzer, DEFAULT_MODEL_DIR

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("grammar-analyzer-backend")

# =====================================================================
# GLOBAL CACHE INSTANCE (Model Caching untuk Cloud Functions/Run)
# =====================================================================
ENABLE_PHRASE_TREE = os.getenv("ENABLE_PHRASE_TREE", os.getenv("USE_BENEPAR", "true")).lower() in ("true", "1", "yes")
USE_BENEPAR = ENABLE_PHRASE_TREE  # Alias backward compatibility

_analyzers_cache: Dict[bool, HierarchicalGrammarAnalyzer] = {}


def get_analyzer(enable_phrase_tree: bool = ENABLE_PHRASE_TREE, use_benepar: Optional[bool] = None) -> HierarchicalGrammarAnalyzer:
    """Mengambil atau menginisialisasi cached analyzer singleton."""
    active_flag = use_benepar if use_benepar is not None else enable_phrase_tree
    if active_flag not in _analyzers_cache:
        logger.info(
            f"Memuat HierarchicalGrammarAnalyzer (model: {DEFAULT_MODEL_DIR}, phrase_tree: {active_flag})..."
        )
        analyzer = HierarchicalGrammarAnalyzer(
            model_dir=DEFAULT_MODEL_DIR,
            enable_phrase_tree=active_flag,
        )
        _analyzers_cache[active_flag] = analyzer
        logger.info(
            f"HierarchicalGrammarAnalyzer siap melayani request. "
            f"(Transformer: {analyzer.is_transformer}, Backbone: {analyzer.transformer_name})"
        )

    return _analyzers_cache[active_flag]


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
            "model_path": str(DEFAULT_MODEL_DIR),
            "model_type": "ModernBERT-base Biaffine ONNX",
            "phrase_tree_enabled": ENABLE_PHRASE_TREE,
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
    enable_phrase_tree: bool = ENABLE_PHRASE_TREE

    if request.method == "POST":
        request_json = request.get_json(silent=True)
        if request_json is not None and isinstance(request_json, dict):
            # Mendukung field 'text' atau 'sentences' dari payload client/extension
            text = request_json.get("text") or request_json.get("sentences")
            if "enable_phrase_tree" in request_json:
                enable_phrase_tree = bool(request_json["enable_phrase_tree"])
            elif "use_benepar" in request_json:
                enable_phrase_tree = bool(request_json["use_benepar"])
        else:
            # Fallback raw text body jika dikirim sebagai text/plain
            raw_text = request.get_data(as_text=True)
            if raw_text:
                text = raw_text

    elif request.method == "GET":
        text = request.args.get("text") or request.args.get("sentences")
        if "enable_phrase_tree" in request.args:
            enable_phrase_tree = request.args.get("enable_phrase_tree", "").lower() in ("true", "1", "yes")
        elif "use_benepar" in request.args:
            enable_phrase_tree = request.args.get("use_benepar", "").lower() in ("true", "1", "yes")

    # 4. Validasi Input
    if not text or not text.strip():
        error_response = {
            "status": "error",
            "error_code": "BAD_REQUEST",
            "message": "Field 'text' atau 'sentences' wajib diisi dalam JSON payload.",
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
        analyzer = get_analyzer(enable_phrase_tree=enable_phrase_tree)

        analysis_result = analyzer.analyze(text.strip())
        elapsed_ms = round((time.time() - start_time) * 1000, 2)

        response_payload = {
            "status": "success",
            "meta": {
                "execution_time_ms": elapsed_ms,
                "spacy_model": analyzer.spacy_model_name,
                "is_transformer": analyzer.is_transformer,
                "transformer_backbone": analyzer.transformer_name,
                "pipeline_components": analyzer.pipe_names,
                "has_constituency_head": getattr(analyzer.onnx_engine, "has_constituency_head", False),
                "phrase_tree_enabled": analyzer.enable_phrase_tree,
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

