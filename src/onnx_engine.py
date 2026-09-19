import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger("grammar-analyzer-backend")

try:
    import onnxruntime as ort
    from tokenizers import Tokenizer, processors
    HAS_ONNX_DEPS = True
except ImportError:
    HAS_ONNX_DEPS = False


class ModernBERTBiaffineOnnxEngine:
    """Zero-PyTorch Inference Engine for Joint UPOS, Biaffine Dependency Parsing,

    and Native Constituency Parsing using ModernBERT dynamic ONNX.
    """

    def __init__(self, model_dir: Path | str):
        if not HAS_ONNX_DEPS:
            raise ImportError(
                "Dependensi 'onnxruntime' dan 'tokenizers' diperlukan untuk menjalankan ModernBERT ONNX Engine. "
                "Silakan instal: pip install onnxruntime tokenizers"
            )

        self.model_dir = Path(model_dir).resolve()

        # File model ONNX standar produksi: best_production.onnx
        self.onnx_path = self.model_dir / "best_production.onnx"
        if not self.onnx_path.exists():
            candidates = list(self.model_dir.glob("*.onnx"))
            if candidates:
                self.onnx_path = candidates[0]
            else:
                raise FileNotFoundError(
                    f"File model ONNX tidak ditemukan di direktori {self.model_dir}."
                )

        # File kamus label & tokenizer
        labels_file = self.model_dir / "labels.json"
        tokenizer_file = self.model_dir / "tokenizer.json"

        if not labels_file.exists():
            raise FileNotFoundError(f"File kamus label 'labels.json' tidak ditemukan di {self.model_dir}")
        if not tokenizer_file.exists():
            raise FileNotFoundError(f"File 'tokenizer.json' tidak ditemukan di {self.model_dir}")

        # Muat kamus label (UPOS, Deprel, dan Constituency)
        with open(labels_file, "r", encoding="utf-8") as f:
            vocab = json.load(f)
            self.id2upos: Dict[int, str] = {int(k): val for k, val in vocab.get("id2upos", {}).items()}
            self.id2deprel: Dict[int, str] = {int(k): val for k, val in vocab.get("id2deprel", {}).items()}
            self.id2constituency: Dict[int, str] = {
                int(k): val for k, val in vocab.get("id2constituency", {}).items()
            }

        # Deteksi metadata arsitektur & presisi
        self.backbone_name = vocab.get("backbone", "ModernBERT-base")
        self.precision = vocab.get("precision", "FP16")
        name_lower = self.onnx_path.name.lower()
        if "fp16" in name_lower or "half" in name_lower:
            self.precision = "FP16"
        elif "int8" in name_lower:
            self.precision = "INT8"
        elif "fp32" in name_lower:
            self.precision = "FP32"
        self.is_quantized = self.precision != "FP32"

        # Muat Tokenizer (Rust fast tokenizers)
        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))
        if self.tokenizer.post_processor is None:
            cls_id = self.tokenizer.token_to_id("[CLS]") or 1
            sep_id = self.tokenizer.token_to_id("[SEP]") or 2
            self.tokenizer.post_processor = processors.TemplateProcessing(
                single="[CLS] $A [SEP]",
                pair="[CLS] $A [SEP] $B:1 [SEP]:1",
                special_tokens=[("[CLS]", cls_id), ("[SEP]", sep_id)],
            )

        # Konfigurasi ONNX Runtime InferenceSession
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 2
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        logger.info(f"Menginisialisasi ONNX Runtime Session dari {self.onnx_path}...")
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"]
        )

        # Deteksi kapabilitas Head model ONNX
        output_names = [o.name for o in self.session.get_outputs()]
        self.has_constituency_head = (
            len(output_names) >= 4
            or any("constituency" in n.lower() or "span" in n.lower() for n in output_names)
        )

        logger.info(
            f"ModernBERTBiaffineOnnxEngine siap. (Model: {self.onnx_path.name}, "
            f"Precision: {self.precision}, Labels: {len(self.id2upos)} UPOS / {len(self.id2deprel)} Deprels / "
            f"{len(self.id2constituency)} Constituents, Constituency Head: {self.has_constituency_head})"
        )

    def predict_tokens(
        self, words: List[str], return_constituency: bool = False
    ) -> Union[Tuple[List[str], List[int], List[str]], Tuple[List[str], List[int], List[str], Optional[str]]]:
        """Menghasilkan prediksi UPOS, head dependensi, deprel, dan optional constituency tree string.

        Args:
            words: Daftar kata dalam satu kalimat (pre-tokenized).
            return_constituency: Jika True, mengembalikan tuple 4-elemen (upos, heads, deprels, parse_string).
                                Jika False, mengembalikan tuple 3-elemen (upos, heads, deprels).

        Returns:
            Tuple of predictions.
        """
        if not words:
            if return_constituency:
                return [], [], [], None
            return [], [], []

        # 1. Tokenisasi subwords dengan pre-tokenized alignment (termasuk [CLS] dan [SEP])
        enc = self.tokenizer.encode(words, is_pretokenized=True)
        word_ids = enc.word_ids

        # 2. Ambil indeks subword pertama untuk setiap kata unik (first subword alignment)
        seen_words = set()
        word_starts: List[int] = []
        for sub_idx, w_idx in enumerate(word_ids):
            if w_idx is not None and w_idx not in seen_words and w_idx < len(words):
                word_starts.append(sub_idx)
                seen_words.add(w_idx)

        # Fallback jika ada token yang tidak terpetakan
        if len(word_starts) != len(words):
            word_starts = []
            for w_target in range(len(words)):
                found = False
                for sub_idx, w_idx in enumerate(word_ids):
                    if w_idx == w_target:
                        word_starts.append(sub_idx)
                        found = True
                        break
                if not found:
                    word_starts.append(min(w_target + 1, len(enc.ids) - 1))

        # 3. Siapkan tensor masukan untuk ONNX
        input_ids = np.array([enc.ids], dtype=np.int64)
        attention_mask = np.array([enc.attention_mask], dtype=np.int64)
        starts = np.array([word_starts], dtype=np.int64)

        # 4. Eksekusi Inferensi ONNX
        outputs = self.session.run(
            None,
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "word_starts": starts,
            }
        )

        upos_logits = outputs[0][0]    # Shape: (num_words, num_upos)
        arc_scores = outputs[1][0]     # Shape: (num_words, num_candidates)
        rel_logits = outputs[2][0]     # Shape: (num_words, num_deprels)

        # 5. Robust Decoding (UPOS + Single-Root Acyclic Dependency Tree)
        pos_preds = np.argmax(upos_logits, axis=-1)
        head_preds = self._decode_dependency_tree(arc_scores)
        rel_preds = np.argmax(rel_logits, axis=-1)

        # 6. Pemetaan ID ke label string
        pred_upos = [self.id2upos.get(int(idx), "X") for idx in pos_preds]
        pred_heads = [int(h) for h in head_preds]
        pred_deprels = [self.id2deprel.get(int(idx), "dep") for idx in rel_preds]

        # 7. Native Constituency Decoding jika Head ke-4 tersedia
        parse_string = None
        if self.has_constituency_head and len(outputs) >= 4:
            constituency_logits = outputs[3][0]  # Shape: (num_words, num_words, num_constituents)
            parse_string = self._decode_constituency_tree(
                constituency_logits, words, pred_upos, self.id2constituency
            )

        if return_constituency:
            return pred_upos, pred_heads, pred_deprels, parse_string
        return pred_upos, pred_heads, pred_deprels

    @staticmethod
    def _decode_constituency_tree(
        span_logits: np.ndarray,
        words: List[str],
        pos_tags: List[str],
        id2constituency: Dict[int, str],
    ) -> str:
        """Lightweight Zero-PyTorch CKY Dynamic Programming Decoder.

        Merekonstruksi pohon frasa hierarkis (bracketed tree string) dari matriks span logits.
        """
        n = len(words)
        if n == 0:
            return ""
        if n == 1:
            pos = pos_tags[0] if pos_tags else "WORD"
            return f"(S ({pos} {words[0]}))"

        # Best span label and score for each span (i, j) where 0 <= i < j <= n
        best_label_id = np.zeros((n, n + 1), dtype=np.int32)
        span_score = np.zeros((n, n + 1), dtype=np.float32)

        for i in range(n):
            for j in range(i + 1, n + 1):
                logits = span_logits[i, j - 1] if span_logits.ndim == 3 else span_logits[i, j]
                none_score = logits[0] if len(logits) > 0 else 0.0
                if len(logits) > 1:
                    non_none_idx = 1 + int(np.argmax(logits[1:]))
                    label_margin = logits[non_none_idx] - none_score
                    if label_margin > 0:
                        best_label_id[i, j] = non_none_idx
                        span_score[i, j] = label_margin
                    else:
                        best_label_id[i, j] = 0
                        span_score[i, j] = 0.0

        # CKY Dynamic Programming
        chart = np.zeros((n, n + 1), dtype=np.float32)
        split = np.zeros((n, n + 1), dtype=np.int32)

        for length in range(1, n + 1):
            for i in range(n - length + 1):
                j = i + length
                if length == 1:
                    chart[i, j] = span_score[i, j]
                else:
                    best_val = -1e9
                    best_k = i + 1
                    for k in range(i + 1, j):
                        val = chart[i, k] + chart[k, j]
                        if val > best_val:
                            best_val = val
                            best_k = k
                    chart[i, j] = best_val + span_score[i, j]
                    split[i, j] = best_k

        # Backtrace pohon rekursif
        def build_tree(i: int, j: int) -> str:
            lbl_id = int(best_label_id[i, j])
            lbl_str = id2constituency.get(lbl_id, "") if lbl_id > 0 else ""

            if j - i == 1:
                pos = pos_tags[i] if (pos_tags and i < len(pos_tags)) else "WORD"
                leaf = f"({pos} {words[i]})"
                if lbl_str and lbl_str != pos:
                    return f"({lbl_str} {leaf})"
                return leaf

            k = int(split[i, j])
            left = build_tree(i, k)
            right = build_tree(k, j)
            sub = f"{left} {right}"

            if not lbl_str:
                if i == 0 and j == n:
                    lbl_str = "S"
                else:
                    return sub
            return f"({lbl_str} {sub})"

        tree_str = build_tree(0, n)
        if not tree_str.startswith("(S"):
            tree_str = f"(S {tree_str})"
        return tree_str

    @staticmethod
    def _decode_dependency_tree(arc_scores: np.ndarray) -> List[int]:
        """Menjamin tepat 1 kata sebagai ROOT (Head=0) dan graf pohon dependensi bebas siklus."""
        num_words = arc_scores.shape[0]
        pred_heads = np.argmax(arc_scores, axis=-1)

        # 1. Pastikan tepat satu kata menjadi ROOT (0)
        root_candidates = np.where(pred_heads == 0)[0]
        if len(root_candidates) == 0:
            best_root = int(np.argmax(arc_scores[:, 0]))
            pred_heads[best_root] = 0
        elif len(root_candidates) > 1:
            best_root = root_candidates[int(np.argmax(arc_scores[root_candidates, 0]))]
            for rc in root_candidates:
                if rc != best_root:
                    non_zero_scores = arc_scores[rc, 1:].copy()
                    pred_heads[rc] = int(np.argmax(non_zero_scores)) + 1
        else:
            best_root = int(root_candidates[0])

        # 2. Pemutusan siklus (*cycle-breaking pass*)
        visited = [0] * num_words
        for start_node in range(num_words):
            curr = start_node + 1
            path = []
            while 0 < curr <= num_words:
                node_idx = curr - 1
                if visited[node_idx] == 1:
                    break
                if node_idx in path:
                    cycle_nodes = path[path.index(node_idx):]
                    min_score = float("inf")
                    weak_node = node_idx
                    for cn in cycle_nodes:
                        h = pred_heads[cn]
                        score = arc_scores[cn, h] if h < arc_scores.shape[1] else -float("inf")
                        if score < min_score:
                            min_score = score
                            weak_node = cn
                    if weak_node != best_root:
                        pred_heads[weak_node] = best_root + 1
                    break
                path.append(node_idx)
                curr = pred_heads[node_idx]
            for p in path:
                visited[p] = 1

        return [int(h) for h in pred_heads]

    def apply_to_doc(self, doc: Any) -> Any:
        """Memasangkan hasil inferensi ModernBERT ONNX ke dalam objek Doc spaCy.

        Memperbarui atribut native:
        - token.pos_ (Universal POS)
        - token.head (Pointer ke head token spaCy)
        - token.dep_ (Dependency relation)
        - sent._.parse_string (Constituency bracketed string jika model memiliki head ke-4)
        """
        if len(doc) == 0:
            return doc

        # Pastikan ekstensi parse_string terdaftar pada Span di spaCy
        try:
            from spacy.tokens import Span
            if not Span.has_extension("parse_string"):
                Span.set_extension("parse_string", default=None)
        except Exception:
            pass

        sents = list(doc.sents) if doc.has_annotation("SENT_START") else [doc[:]]
        for sent in sents:
            words = [t.text for t in sent]
            if not words:
                continue

            pred_upos, pred_heads, pred_deprels, parse_string = self.predict_tokens(
                words, return_constituency=True
            )

            num_tokens = min(len(sent), len(pred_upos))
            for i in range(num_tokens):
                token = sent[i]
                token.pos_ = pred_upos[i]

                h_idx = pred_heads[i]
                if h_idx == 0 or h_idx == (i + 1) or h_idx > len(sent):
                    token.head = token
                    token.dep_ = "ROOT"
                else:
                    token.head = doc[sent.start + h_idx - 1]
                    token.dep_ = pred_deprels[i]

            if parse_string and hasattr(sent._, "parse_string"):
                sent._.parse_string = parse_string

        return doc


# Alias untuk backward compatibility
DeBERTaBiaffineOnnxEngine = ModernBERTBiaffineOnnxEngine
