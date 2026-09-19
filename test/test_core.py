import unittest
import sys
import os
from pathlib import Path
from nltk import Tree

# Ensure src is in sys.path
src_path = str(Path(__file__).parent.parent / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from core import HierarchicalGrammarAnalyzer


class TestHierarchicalGrammarAnalyzer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            # Menggunakan model default (assets/model-best transformer jika tersedia)
            cls.analyzer = HierarchicalGrammarAnalyzer(use_benepar=False)
        except Exception:
            cls.analyzer = None

    def test_model_info_and_structure(self):
        """Test model path and model metadata."""
        self.assertIsNotNone(self.analyzer)
        self.assertTrue(self.analyzer.model_dir.exists())
        self.assertTrue(
            "best_production" in str(self.analyzer.model_dir)
        )

        if self.analyzer:
            info = self.analyzer.get_model_info()
            self.assertIn("model_name_or_path", info)
            self.assertIn("pipeline_components", info)
            self.assertTrue(info["is_transformer"])
            self.assertTrue(
                info["transformer_backbone"].startswith("ModernBERT-base")
                or info["transformer_backbone"].startswith("DeBERTa-v3-base")
            )


    def test_safe_explain(self):
        """Test that safe_explain provides human-readable explanations."""
        self.assertEqual(HierarchicalGrammarAnalyzer.safe_explain(""), "N/A")
        self.assertEqual(HierarchicalGrammarAnalyzer.safe_explain(None), "N/A")
        
        # Standard POS tags
        noun_exp = HierarchicalGrammarAnalyzer.safe_explain("NOUN")
        self.assertIn("noun", noun_exp.lower())
        
        verb_exp = HierarchicalGrammarAnalyzer.safe_explain("VERB")
        self.assertIn("verb", verb_exp.lower())

        # Custom / Constituent phrase tags
        np_exp = HierarchicalGrammarAnalyzer.safe_explain("NP")
        self.assertIn("noun phrase", np_exp.lower())
        
        vp_exp = HierarchicalGrammarAnalyzer.safe_explain("VP")
        self.assertIn("verb phrase", vp_exp.lower())
        
        pp_exp = HierarchicalGrammarAnalyzer.safe_explain("PP")
        self.assertIn("prepositional phrase", pp_exp.lower())
        
        sbar_exp = HierarchicalGrammarAnalyzer.safe_explain("SBAR")
        self.assertIn("subordinating clause", sbar_exp.lower())

        # Morphology features
        sing_exp = HierarchicalGrammarAnalyzer.safe_explain("Sing")
        self.assertIn("singular", sing_exp.lower())
        
        pres_exp = HierarchicalGrammarAnalyzer.safe_explain("Pres")
        self.assertIn("present", pres_exp.lower())

    def test_map_syntactic_role(self):
        """Test mapping of dependency tags to traditional S-P-O-K roles."""
        self.assertIn("Subject", HierarchicalGrammarAnalyzer.map_syntactic_role("nsubj"))
        self.assertIn("Passive Subject", HierarchicalGrammarAnalyzer.map_syntactic_role("nsubjpass"))
        self.assertIn("Predicate", HierarchicalGrammarAnalyzer.map_syntactic_role("ROOT"))
        self.assertIn("Direct Object", HierarchicalGrammarAnalyzer.map_syntactic_role("dobj"))
        self.assertIn("Direct Object", HierarchicalGrammarAnalyzer.map_syntactic_role("obj"))
        self.assertIn("Indirect Object", HierarchicalGrammarAnalyzer.map_syntactic_role("iobj"))
        self.assertIn("Keterangan", HierarchicalGrammarAnalyzer.map_syntactic_role("advmod"))
        self.assertIn("Modifier", HierarchicalGrammarAnalyzer.map_syntactic_role("unknown_tag"))

    def test_recursive_phrase_tree_construction(self):
        """Test converting an NLTK parse tree into recursive AST dictionary."""
        if not self.analyzer:
            self.skipTest("spaCy model not loaded")

        # Create mock sentence tokens
        doc = self.analyzer.nlp("The engineer fixes the server")
        tokens = list(doc)

        # Mock NLTK Tree structure (Approach 1: Recursive AST Tree)
        # (S (NP (DT The) (NN engineer)) (VP (VBZ fixes) (NP (DT the) (NN server))))
        tree_str = "(S (NP (DT The) (NN engineer)) (VP (VBZ fixes) (NP (DT the) (NN server))))"
        nltk_tree = Tree.fromstring(tree_str)

        token_tracker = [0]
        tree_dict = self.analyzer._build_recursive_phrase_tree(nltk_tree, token_tracker, tokens)

        # Check root node (S)
        self.assertEqual(tree_dict["node_type"], "clause")
        self.assertEqual(tree_dict["label"], "S")
        self.assertEqual(tree_dict["token_span"], {"start_token_id": 0, "end_token_id": 5})
        self.assertEqual(len(tree_dict["children"]), 2)

        # Check first child (NP: The engineer)
        np_child = tree_dict["children"][0]
        self.assertEqual(np_child["node_type"], "phrase")
        self.assertEqual(np_child["label"], "NP")
        self.assertEqual(np_child["token_span"], {"start_token_id": 0, "end_token_id": 2})
        self.assertEqual(len(np_child["children"]), 2)

        # Check second child (VP: fixes the server)
        vp_child = tree_dict["children"][1]
        self.assertEqual(vp_child["node_type"], "phrase")
        self.assertEqual(vp_child["label"], "VP")
        self.assertEqual(vp_child["token_span"], {"start_token_id": 2, "end_token_id": 5})

        # Check nested NP inside VP (NP: the server)
        nested_np = vp_child["children"][1]
        self.assertEqual(nested_np["node_type"], "phrase")
        self.assertEqual(nested_np["label"], "NP")
        self.assertEqual(nested_np["token_span"], {"start_token_id": 3, "end_token_id": 5})

    def test_native_cky_constituency_decoder(self):
        """Test the native Zero-PyTorch CKY dynamic programming decoder."""
        import numpy as np
        from onnx_engine import ModernBERTBiaffineOnnxEngine

        words = ["The", "engineer", "fixes", "the", "server"]
        pos_tags = ["DET", "NOUN", "VERB", "DET", "NOUN"]
        id2constituency = {0: "NONE", 1: "S", 2: "NP", 3: "VP"}

        # Matriks logits sintetis (5, 5, 4): span (i, j-1)
        # 0..4, 0..4
        span_logits = np.full((5, 5, 4), -5.0, dtype=np.float32)
        span_logits[:, :, 0] = 0.0  # Default NONE

        # Span (0, 1) -> "The engineer" => NP (label 2)
        span_logits[0, 1, 2] = 10.0
        # Span (3, 4) -> "the server" => NP (label 2)
        span_logits[3, 4, 2] = 10.0
        # Span (2, 4) -> "fixes the server" => VP (label 3)
        span_logits[2, 4, 3] = 10.0
        # Span (0, 4) -> entire sentence => S (label 1)
        span_logits[0, 4, 1] = 15.0

        tree_str = ModernBERTBiaffineOnnxEngine._decode_constituency_tree(
            span_logits, words, pos_tags, id2constituency
        )

        self.assertTrue(tree_str.startswith("(S"))
        self.assertIn("(NP", tree_str)
        self.assertIn("(VP", tree_str)
        
        # Verifikasi bahwa string bracketed valid dan dapat diparsing oleh NLTK Tree
        parsed_tree = Tree.fromstring(tree_str)
        self.assertEqual(parsed_tree.label(), "S")

    def test_analyze_empty_and_whitespace(self):
        """Test analyzer handling empty strings or whitespace."""
        if not self.analyzer:
            self.skipTest("spaCy model not loaded")

        res_empty = self.analyzer.analyze("")
        self.assertEqual(res_empty["sentences"], [])

        res_spaces = self.analyzer.analyze("   \n  ")
        self.assertEqual(res_spaces["sentences"], [])

    def test_analyze_sentence_structure(self):
        """Test end-to-end output structure of analyze()."""
        if not self.analyzer:
            self.skipTest("spaCy model not loaded")

        text = "The smart engineer fixes the server."
        res = self.analyzer.analyze(text)

        self.assertEqual(res["input_text"], text)
        self.assertEqual(len(res["sentences"]), 1)

        sent = res["sentences"][0]
        self.assertIn("tokens", sent)
        self.assertIn("syntax_layer_3", sent)

        tokens = sent["tokens"]
        self.assertEqual(len(tokens), 7)  # The, smart, engineer, fixes, the, server, .

        # Check Token fields (Lexical, POS, Morphology, and Dependency)
        first_token = tokens[0]
        self.assertEqual(first_token["surface_form"], "The")
        self.assertIn("lemma", first_token)
        self.assertIn("upos", first_token["pos"])
        self.assertIn("label", first_token["pos"]["upos"])
        self.assertIn("explanation", first_token["pos"]["upos"])
        self.assertIn("xpos", first_token["pos"])
        self.assertIn("label", first_token["pos"]["xpos"])
        self.assertIn("explanation", first_token["pos"]["xpos"])
        self.assertIn("morphology", first_token)

        # Check Embedded Dependency
        self.assertIn("dependency", first_token)
        self.assertIn("head_id", first_token["dependency"])
        self.assertIn("head_text", first_token["dependency"])
        self.assertIn("dep_label", first_token["dependency"])
        self.assertIn("dep_explanation", first_token["dependency"])
        self.assertIn("syntactic_role", first_token["dependency"])

        self.assertTrue(any(t["dependency"]["dep_label"] == "ROOT" for t in tokens))
        self.assertTrue(any("Predicate" in t["dependency"]["syntactic_role"] or "Root" in t["dependency"]["syntactic_role"] for t in tokens))
        self.assertTrue(all(t["dependency"]["syntactic_role"] != "" for t in tokens))


if __name__ == "__main__":
    unittest.main()
