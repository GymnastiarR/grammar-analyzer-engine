import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import nltk
from nltk import Tree
import spacy
from spacy.tokens import Doc, Span, Token

# Pastikan sys.path memiliki direktori file ini agar import internal selalu bekerja
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

# Import ModernBERT / DeBERTa ONNX Engine
try:
    from onnx_engine import ModernBERTBiaffineOnnxEngine, DeBERTaBiaffineOnnxEngine
except ImportError:
    from src.onnx_engine import ModernBERTBiaffineOnnxEngine, DeBERTaBiaffineOnnxEngine

logger = logging.getLogger("grammar-analyzer-backend")

# Lokasi aset model standar produksi (assets/best_production)
DEFAULT_HF_REPO = os.environ.get("HF_MODEL_REPO", "Gymnastiar/modernbert-grammar-analyzer")
PRODUCTION_ASSET_DIR = CURRENT_DIR / "assets" / "best_production"


def download_from_hf(repo_id: str, target_dir: Optional[Path] = None) -> Path:
    """Mengunduh dan mencache aset model dari Hugging Face Hub."""
    from huggingface_hub import snapshot_download

    hf_token = os.environ.get("HF_TOKEN")
    logger.info(f"Mengunduh model dari Hugging Face Hub: {repo_id}...")
    local_dir = snapshot_download(
        repo_id=repo_id,
        allow_patterns=["*.onnx", "*.json"],
        token=hf_token,
        local_dir=str(target_dir) if target_dir else None,
    )
    return Path(local_dir)


def resolve_model_path(model_dir_or_repo: Optional[Path | str] = None) -> Path:
    """Mencari direktori model produksi (assets/best_production).

    Jika model belum ada di direktori lokal (misal di Cloud Run / fresh clone),
    otomatis mengunduh dari Hugging Face Hub.
    """
    # 1. Jika caller memberikan path eksplisit
    if model_dir_or_repo:
        p = Path(model_dir_or_repo)
        if p.exists() and list(p.glob("*.onnx")):
            return p
        if "/" in str(model_dir_or_repo) and not p.exists():
            return download_from_hf(str(model_dir_or_repo), target_dir=PRODUCTION_ASSET_DIR)

    # 2. Cek environment variable GRAMMAR_ANALYZER_MODEL_DIR
    env_dir = os.environ.get("GRAMMAR_ANALYZER_MODEL_DIR")
    if env_dir:
        p = Path(env_dir)
        if p.exists() and list(p.glob("*.onnx")):
            return p

    # 3. Direktori model standar produksi: assets/best_production
    if PRODUCTION_ASSET_DIR.exists() and list(PRODUCTION_ASSET_DIR.glob("*.onnx")):
        return PRODUCTION_ASSET_DIR

    # Fallback cek root assets/best_production
    parent_asset_dir = CURRENT_DIR.parent / "assets" / "best_production"
    if parent_asset_dir.exists() and list(parent_asset_dir.glob("*.onnx")):
        return parent_asset_dir

    # 4. Unduh dari Hugging Face Hub ke assets/best_production
    hf_repo = os.environ.get("HF_MODEL_REPO", DEFAULT_HF_REPO)
    logger.info(
        f"Model lokal tidak ditemukan di {PRODUCTION_ASSET_DIR}. Mengunduh otomatis dari Hugging Face Hub: {hf_repo}..."
    )
    return download_from_hf(hf_repo, target_dir=PRODUCTION_ASSET_DIR)


DEFAULT_MODEL_DIR = resolve_model_path()


# Pemetaan UPOS ke XPOS (Penn Treebank default tag) sebagai fallback saat inferensi murni UPOS
UPOS_TO_XPOS_FALLBACK = {
    "ADJ": "JJ",
    "ADP": "IN",
    "ADV": "RB",
    "AUX": "MD",
    "CCONJ": "CC",
    "DET": "DT",
    "INTJ": "UH",
    "NOUN": "NN",
    "NUM": "CD",
    "PART": "RP",
    "PRON": "PRP",
    "PROPN": "NNP",
    "PUNCT": ".",
    "SCONJ": "IN",
    "SYM": "$",
    "VERB": "VB",
    "X": "FW",
}


class HierarchicalGrammarAnalyzer:
    """Grammar Analyzer for Layer 1 (Tokens & Lexical), Layer 2 (Morphology),
    and Layer 3 (Syntax & Hierarchical Phrase Tree) using DeBERTa-v3 Base Biaffine INT8 ONNX.
    """

    def __init__(
        self,
        model_dir: Optional[Path | str] = None,
        use_benepar: bool = False,
        enable_phrase_tree: Optional[bool] = None,
        benepar_model: str = "benepar_en3",
    ):
        """Initialize the Grammar Analyzer with ModernBERT Multi-Head ONNX Engine.

        Args:
            model_dir: Path of model directory (defaults to ModernBERT asset).
            use_benepar: [Deprecated] Flag to enable phrase parsing (kept for backward compatibility).
            enable_phrase_tree: Flag to enable constituency phrase parsing.
            benepar_model: [Deprecated] Kept for backward compatibility.
        """
        self.model_dir = resolve_model_path(model_dir)
        self.spacy_model_name = str(self.model_dir)

        if enable_phrase_tree is not None:
            self.enable_phrase_tree = enable_phrase_tree
        else:
            self.enable_phrase_tree = use_benepar or True
        self.use_benepar = self.enable_phrase_tree  # Alias untuk backward compatibility
        self.benepar_model_name = benepar_model

        logger.info(f"Memuat ModernBERT Biaffine ONNX Engine dari {self.model_dir}...")
        self.onnx_engine = ModernBERTBiaffineOnnxEngine(self.model_dir)
        self.is_deberta_onnx = True
        self.is_transformer = True
        model_tag = getattr(self.onnx_engine, "backbone_name", "ModernBERT-base")
        quant_tag = getattr(self.onnx_engine, "precision", "FP16")
        self.transformer_name = f"{model_tag} (Biaffine ONNX {quant_tag})"

        # Inisialisasi pipeline spaCy dasar untuk tokenizer & lemmatizer dasar
        try:
            self.nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
        except Exception:
            self.nlp = spacy.blank("en")
            if "sentencizer" not in self.nlp.pipe_names:
                self.nlp.add_pipe("sentencizer")

        self.pipe_names = ["sentencizer", "modernbert_biaffine_onnx"]

    def get_model_info(self) -> Dict[str, Any]:
        """Returns structured information about the loaded model."""
        return {
            "model_name_or_path": self.spacy_model_name,
            "pipeline_components": self.pipe_names,
            "is_transformer": True,
            "transformer_backbone": self.transformer_name,
            "has_constituency_head": getattr(self.onnx_engine, "has_constituency_head", False),
            "phrase_tree_enabled": self.enable_phrase_tree,
            "benepar_enabled": self.use_benepar,
        }

    @staticmethod
    def safe_explain(tag: Optional[str]) -> str:
        """Retrieves explanation for tags via spacy.explain() with custom fallbacks

        for Universal Dependencies morphology and Penn Treebank phrase/clause tags.
        """
        if not tag:
            return "N/A"

        tag_clean = tag.strip()
        custom_glossary = {
            # Universal Dependencies POS Tags
            "ADJ": "Adjective (Kata Sifat)",
            "ADP": "Adposition / Preposition (Preposisi / Kata Depan)",
            "ADV": "Adverb (Kata Keterangan)",
            "AUX": "Auxiliary Verb (Kata Kerja Bantu)",
            "CCONJ": "Coordinating Conjunction (Kata Hubung Setara)",
            "DET": "Determiner (Penentu / Kata Sandang)",
            "INTJ": "Interjection (Kata Seru)",
            "NOUN": "Noun (Kata Benda)",
            "NUM": "Numeral (Bilangan / Angka)",
            "PART": "Particle (Partikel)",
            "PRON": "Pronoun (Kata Ganti)",
            "PROPN": "Proper Noun (Nama Diri)",
            "PUNCT": "Punctuation (Tanda Baca)",
            "SCONJ": "Subordinating Conjunction (Kata Hubung Bertingkat)",
            "SYM": "Symbol (Simbol)",
            "VERB": "Verb (Kata Kerja Utama)",
            "X": "Other / Unknown Category",
            # Phrases & Clauses
            "S": "Simple declarative clause (Klausa deklaratif utama)",
            "SBAR": "Subordinating clause (Klausa subordinatif / anak kalimat)",
            "SBARQ": "Direct wh-question clause",
            "SINV": "Inverted declarative sentence",
            "SQ": "Inverted yes/no question",
            "NP": "Noun Phrase (Frasa Nomina)",
            "VP": "Verb Phrase (Frasa Verba)",
            "PP": "Prepositional Phrase (Frasa Preposisi)",
            "ADJP": "Adjective Phrase (Frasa Adjektiva)",
            "ADVP": "Adverb Phrase (Frasa Adverbia)",
            "PRT": "Particle (Partikel)",
            "WHNP": "Wh-noun Phrase (Frasa tanya kata benda)",
            "WHPP": "Wh-prepositional Phrase",
            "WHADVP": "Wh-adverbial Phrase",
            "CONJP": "Conjunction Phrase (Frasa Konjungsi)",
            "INTJ": "Interjection (Kata Seru)",
            "FRAG": "Fragment (Fragmen Kalimat)",
            "PRN": "Parenthetical (Ungkapan sisipan / dalam kurung)",
            "LST": "List marker",
            "UCP": "Unlike coordinated phrase",
            # UD Morphological Values
            "Sing": "Singular (Tunggal)",
            "Plur": "Plural (Jamak)",
            "Dual": "Dual (Ganda)",
            "Pres": "Present Tense (Kala Kini)",
            "Past": "Past Tense (Kala Lampau)",
            "Fut": "Future Tense (Kala Mendatang)",
            "Fin": "Finite Verb (Verba Terkonjugasi Penuh)",
            "Inf": "Infinitive (Bentuk Dasar Tanpa Konjugasi)",
            "Part": "Participle (Bentuk Partisipel)",
            "Ger": "Gerund (Bentuk Gerund / -ing)",
            "Perf": "Perfective Aspect (Aspek Perfektif / Selesai)",
            "Prog": "Progressive / Continuous Aspect (Aspek Berlangsung)",
            "Ind": "Indicative Mood (Modus Indikatif / Realitas)",
            "Imp": "Imperative Mood (Modus Imperatif / Perintah)",
            "Sub": "Subjunctive Mood (Modus Subjungtif / Pengandaian)",
            "Act": "Active Voice (Diatesis Aktif)",
            "Pass": "Passive Voice (Diatesis Pasif)",
            "Nom": "Nominative Case (Kasus Subjek)",
            "Acc": "Accusative Case (Kasus Objek)",
            "Gen": "Genitive Case (Kasus Kepemilikan)",
            "Dat": "Dative Case (Kasus Penerima)",
            "Pos": "Positive Degree (Tingkat Positif)",
            "Cmp": "Comparative Degree (Tingkat Komparatif)",
            "Sup": "Superlative Degree (Tingkat Superlatif)",
            "Def": "Definite (Definit / Tertentu)",
            "Art": "Article (Kata Sandang)",
            "Neg": "Negative Polarity (Polaritas Negatif)",
            "1": "1st Person (Orang Pertama)",
            "2": "2nd Person (Orang Kedua)",
            "3": "3rd Person (Orang Ketiga)",
            "Masc": "Masculine Gender (Gender Maskulin)",
            "Fem": "Feminine Gender (Gender Feminin)",
            "Neut": "Neuter Gender (Gender Netral)",
            "Peri": "Period (Tanda Titik)",
            # Dependency Relations
            "root": "Root of the sentence (Inti Kalimat)",
            "ROOT": "Root of the sentence (Inti Kalimat)",
            "nsubj": "Nominal subject (Subjek Nomina)",
            "nsubjpass": "Passive nominal subject (Subjek Pasif)",
            "csubj": "Clausal subject (Subjek Berupa Klausa)",
            "obj": "Direct object (Objek Langsung)",
            "dobj": "Direct object (Objek Langsung)",
            "iobj": "Indirect object (Objek Tak Langsung)",
            "obl": "Oblique nominal (Keterangan)",
            "advmod": "Adverbial modifier (Pewatas Adverbial)",
            "amod": "Adjectival modifier (Pewatas Adjektiva)",
            "aux": "Auxiliary verb (Kata Kerja Bantu)",
            "auxpass": "Passive auxiliary (Bantu Pasif)",
            "cop": "Copula (Kopula)",
            "det": "Determiner (Penentu / Kata Sandang)",
            "mark": "Marker / Conjunction (Penanda Klausa)",
            "cc": "Coordinating conjunction (Kata Hubung)",
            "conj": "Conjunct (Unsur Konjungsi)",
            "case": "Case marker (Preposisi / Kasus)",
            "compound": "Compound (Kata Majemuk)",
            "flat": "Flat multiword expression",
            "appos": "Appositional modifier (Aposisi)",
            "acl": "Clausal modifier of noun (Pewatas Klausa)",
            "advcl": "Adverbial clause modifier (Anak Kalimat Keterangan)",
            "ccomp": "Clausal complement (Klausa Pelengkap)",
            "xcomp": "Open clausal complement (Pelengkap Terbuka)",
            "nummod": "Numeric modifier (Pewatas Angka)",
            "expl": "Expletive (Ekspletif)",
            "discourse": "Discourse element (Unsur Wacana)",
            "punct": "Punctuation (Tanda Baca)",
            "fixed": "Fixed multiword expression",
        }

        if tag_clean in custom_glossary:
            return custom_glossary[tag_clean]

        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            explanation = spacy.explain(tag_clean)

        if explanation:
            return explanation

        return custom_glossary.get(tag_clean, "Syntactic Constituent / Grammatical Label")

    @staticmethod
    def map_syntactic_role(dep_label: str) -> str:
        """Maps dependency tags to traditional grammatical functions (S-P-O-K)."""
        clean_label = dep_label.lower() if dep_label else ""
        roles = {
            "root": "Predicate / Root (Predikat Inti)",
            "nsubj": "Subject (Subjek Pelaku)",
            "nsubjpass": "Passive Subject (Subjek Pasif)",
            "csubj": "Clausal Subject (Subjek Klausa)",
            "csubjpass": "Clausal Passive Subject",
            "dobj": "Direct Object (Objek Langsung)",
            "obj": "Direct Object (Objek Langsung)",
            "iobj": "Indirect Object (Objek Tak Langsung / Penerima)",
            "pobj": "Object of Preposition (Objek Preposisi)",
            "attr": "Attribute Complement (Pelengkap Atribut)",
            "acomp": "Adjectival Complement (Pelengkap Sifat)",
            "xcomp": "Open Clausal Complement (Pelengkap Klausa)",
            "ccomp": "Clausal Complement (Klausa Pelengkap)",
            "advmod": "Adverbial Modifier (Keterangan)",
            "npadvmod": "Noun Phrase Adverbial (Keterangan Nomina)",
            "prep": "Prepositional Modifier (Keterangan Preposisi)",
            "obl": "Oblique Modifier (Keterangan Tambahan)",
            "amod": "Adjective Modifier (Penerang Sifat)",
            "det": "Determiner (Penentu / Kata Sandang)",
            "aux": "Auxiliary Verb (Kata Kerja Bantu)",
            "auxpass": "Passive Auxiliary (Bantu Pasif)",
            "cop": "Copula (Kopula)",
            "compound": "Compound Word (Kata Majemuk)",
            "conj": "Conjunct (Unsur Koordinatif)",
            "cc": "Coordinating Conjunction (Kata Hubung)",
            "mark": "Marker / Subordinator (Penanda Anak Kalimat)",
            "punct": "Punctuation (Tanda Baca)",
            "poss": "Possessive Modifier (Penanda Kepemilikan)",
            "case": "Case Marker (Penanda Kasus / Preposisi)",
            "nummod": "Numeric Modifier (Penerang Bilangan)",
            "acl": "Adnominal Clause Modifier (Klausa Penjelas Nomina)",
            "advcl": "Adverbial Clause (Anak Kalimat Keterangan)",
            "appos": "Appositive Modifier (Keterangan Aposisi)",
            "expl": "Expletive (Subjek Semu)",
            "discourse": "Discourse Element (Partikel Wacana)",
            "flat": "Flat Multiword (Frasa Datar)",
            "fixed": "Fixed Multiword Expression",
            "parataxis": "Parataxis (Klausa Berdampingan)",
            "vocative": "Vocative (Kata Sapaan)",
            "reparandum": "Speech Repair / Interruption",
        }
        return roles.get(clean_label, "Modifier / Dependent Element")

    def _build_recursive_phrase_tree(
        self,
        nltk_tree: Tree,
        token_tracker: List[int],
        sent_tokens: List[Token],
    ) -> Dict[str, Any]:
        """Recursively converts NLTK Tree from Benepar into hierarchical AST-like JSON."""
        if isinstance(nltk_tree, str):
            token = sent_tokens[token_tracker[0]]
            token_tracker[0] += 1
            return {
                "node_type": "token_leaf",
                "label": "WORD",
                "label_explanation": "Word Token",
                "text": token.text,
                "token_id": token.i,
                "character_span": {
                    "start": token.idx,
                    "end": token.idx + len(token.text),
                },
            }

        label = nltk_tree.label()
        start_token_idx = token_tracker[0]

        children = []
        for child in nltk_tree:
            children.append(
                self._build_recursive_phrase_tree(
                    child, token_tracker, sent_tokens
                )
            )

        end_token_idx = token_tracker[0]
        start_tok = sent_tokens[start_token_idx]
        end_tok = sent_tokens[end_token_idx - 1]

        clause_labels = {"S", "SBAR", "SINV", "SQ", "SBARQ"}
        phrase_labels = {
            "NP", "VP", "PP", "ADJP", "ADVP", "WHNP", "WHPP", "WHADVP",
            "CONJP", "PRT", "INTJ", "FRAG", "PRN", "UCP",
        }

        if label in clause_labels:
            node_type = "clause"
        elif label in phrase_labels or len(children) > 1:
            node_type = "phrase"
        else:
            node_type = "pos_tag"

        return {
            "node_type": node_type,
            "label": label,
            "label_explanation": self.safe_explain(label),
            "text": " ".join([t.text for t in sent_tokens[start_token_idx:end_token_idx]]),
            "token_span": {
                "start_token_id": start_tok.i,
                "end_token_id": end_tok.i + 1,
            },
            "character_span": {
                "start": start_tok.idx,
                "end": end_tok.idx + len(end_tok.text),
            },
            "children": children,
        }

    def _infer_token_morphology(self, token: Token) -> Dict[str, str]:
        """Rule-based heuristic morphology inference when full morphological tagger is absent."""
        morph: Dict[str, str] = {}
        pos = token.pos_
        lower = token.text.lower()

        if pos == "NOUN":
            if lower.endswith("s") and not lower.endswith(("ss", "us", "is")):
                morph["Number"] = "Plur"
            else:
                morph["Number"] = "Sing"
        elif pos == "PROPN":
            morph["Number"] = "Sing"
        elif pos == "VERB":
            if lower.endswith("ed"):
                morph["Tense"] = "Past"
                morph["VerbForm"] = "Fin"
            elif lower.endswith("ing"):
                morph["Aspect"] = "Prog"
                morph["VerbForm"] = "Part"
            elif lower.endswith(("s", "es")) and not lower.endswith("ss"):
                morph["Tense"] = "Pres"
                morph["Person"] = "3"
                morph["Number"] = "Sing"
                morph["VerbForm"] = "Fin"
            else:
                morph["VerbForm"] = "Fin"
        elif pos == "DET":
            if lower == "the":
                morph["Definite"] = "Def"
                morph["PronType"] = "Art"
            elif lower in ("a", "an"):
                morph["Definite"] = "Ind"
                morph["PronType"] = "Art"
        elif pos == "PRON":
            morph["PronType"] = "Prs"
            if lower in ("he", "she", "it", "i", "me", "him", "her"):
                morph["Number"] = "Sing"
            elif lower in ("we", "they", "us", "them"):
                morph["Number"] = "Plur"

        return morph

    def analyze_token(self, token: Token) -> Dict[str, Any]:
        """Analyzes Layer 1 (Lexical), Layer 2 (Morphology), and Dependency Syntax for a single token."""
        morph_dict = token.morph.to_dict()
        if not morph_dict:
            morph_dict = self._infer_token_morphology(token)

        morph_detailed = {
            feature_name: {
                "value": feature_val,
                "explanation": self.safe_explain(feature_val),
            }
            for feature_name, feature_val in morph_dict.items()
        }

        # Fallback XPOS (Penn Treebank) jika tidak disediakan
        xpos_label = token.tag_ if token.tag_ else UPOS_TO_XPOS_FALLBACK.get(token.pos_, token.pos_)

        # Fallback Lemma jika kosong
        lemma_text = token.lemma_ if (token.lemma_ and token.lemma_ != "") else token.text.lower()

        # Label dependensi (ubah 'root' menjadi 'ROOT' untuk konsistensi spaCy jika root)
        dep_label = token.dep_
        if dep_label.lower() == "root":
            dep_label = "ROOT"

        return {
            "id": token.i,
            "surface_form": token.text,
            "lemma": lemma_text,
            "character_offset": {
                "start": token.idx,
                "end": token.idx + len(token.text),
            },
            "pos": {
                "upos": {
                    "label": token.pos_,
                    "explanation": self.safe_explain(token.pos_),
                },
                "xpos": {
                    "label": xpos_label,
                    "explanation": self.safe_explain(xpos_label),
                },
            },
            "morphology": morph_detailed,
            "dependency": {
                "head_id": token.head.i,
                "head_text": token.head.text,
                "dep_label": dep_label,
                "dep_explanation": self.safe_explain(dep_label),
                "syntactic_role": self.map_syntactic_role(dep_label),
            },
        }

    def analyze(self, text: str) -> Dict[str, Any]:
        """Performs full Grammar Analysis (Layers 1 to 3) on the given text.

        Returns structured dictionary with tokens (lexical, morphology, dependency)
        and hierarchical phrase trees.
        """
        if not text or not text.strip():
            return {"input_text": text, "sentences": []}

        doc: Doc = self.nlp(text)
        self.onnx_engine.apply_to_doc(doc)

        result = {"input_text": text, "sentences": []}

        for sent_idx, sent in enumerate(doc.sents):
            sent_tokens = list(sent)

            # Tokens dengan Leksikal, Morfologi, dan Dependensi
            tokens_data = [self.analyze_token(token) for token in sent_tokens]

            # Layer 3: Hierarchical Phrase Tree (Native ONNX Constituency AST)
            phrase_tree_root = None
            if self.enable_phrase_tree and hasattr(sent._, "parse_string") and sent._.parse_string:
                try:
                    nltk_tree = Tree.fromstring(sent._.parse_string)
                    token_tracker = [0]
                    phrase_tree_root = self._build_recursive_phrase_tree(
                        nltk_tree, token_tracker, sent_tokens
                    )
                except Exception as e:
                    logger.warning(f"Error parsing sentence tree: {e}")

            result["sentences"].append(
                {
                    "sentence_id": sent_idx,
                    "sentence_text": sent.text,
                    "tokens": tokens_data,
                    "syntax_layer_3": {
                        "hierarchical_phrase_tree": phrase_tree_root,
                    },
                }
            )

        return result
