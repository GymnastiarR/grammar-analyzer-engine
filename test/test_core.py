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
            cls.analyzer = HierarchicalGrammarAnalyzer(spacy_model="en_core_web_sm", use_benepar=False)
        except Exception:
            cls.analyzer = None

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
        self.assertIn("tokens_layer_1_and_2", sent)
        self.assertIn("syntax_layer_3", sent)

        tokens = sent["tokens_layer_1_and_2"]
        self.assertEqual(len(tokens), 7)  # The, smart, engineer, fixes, the, server, .

        # Check Layer 1 & 2 token fields
        first_token = tokens[0]
        self.assertEqual(first_token["surface_form"], "The")
        self.assertIn("lemma", first_token)
        self.assertIn("upos", first_token["pos"])
        self.assertIn("upos_explanation", first_token["pos"])
        self.assertIn("morphology", first_token)

        # Check Layer 3 dependencies
        deps = sent["syntax_layer_3"]["dependencies"]
        self.assertEqual(len(deps), 7)
        self.assertTrue(any(d["dep_label"] == "ROOT" for d in deps))
        self.assertTrue(any("Subject" in d["syntactic_role"] for d in deps))


if __name__ == "__main__":
    unittest.main()
