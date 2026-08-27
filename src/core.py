import json
from typing import Any, Dict, List, Optional
import nltk
from nltk import Tree
import spacy
from spacy.tokens import Doc, Span, Token


class HierarchicalGrammarAnalyzer:
    """Grammar Analyzer for Layer 1 (Tokens & Lexical), Layer 2 (Morphology),

    and Layer 3 (Syntax & Hierarchical Phrase Tree) using spaCy and benepar.
    """

    def __init__(
        self,
        spacy_model: str = "en_core_web_md",
        use_benepar: bool = True,
        benepar_model: str = "benepar_en3",
    ):
        """Initialize the Grammar Analyzer with spaCy and optionally benepar.

        Args:
            spacy_model: Name of the spaCy pipeline (e.g. 'en_core_web_md',
              'en_core_web_sm').
            use_benepar: Flag to enable constituency/hierarchical phrase
              parsing.
            benepar_model: Model name for benepar (default: 'benepar_en3').
        """
        self.spacy_model_name = spacy_model
        self.use_benepar = use_benepar
        self.benepar_model_name = benepar_model

        try:
            self.nlp = spacy.load(spacy_model)
        except OSError:
            # Fallback to sm if md not found, or prompt download
            try:
                self.nlp = spacy.load("en_core_web_sm")
                self.spacy_model_name = "en_core_web_sm"
            except OSError:
                raise OSError(
                    f"Model spaCy '{spacy_model}' tidak ditemukan. "
                    f"Jalankan: python -m spacy download {spacy_model}"
                )

        if self.use_benepar:
            self._setup_benepar()

    def _setup_benepar(self) -> None:
        """Configures Benepar into spaCy's pipeline."""
        try:
            import benepar

            nltk.download("punkt", quiet=True)
            nltk.download("punkt_tab", quiet=True)

            try:
                benepar.download(self.benepar_model_name)
            except Exception:
                pass

            if "benepar" not in self.nlp.pipe_names:
                self.nlp.add_pipe(
                    "benepar", config={"model": self.benepar_model_name}
                )
        except Exception as e:
            # Benepar failed to load or not installed
            print(f"[Warning] Gagal memuat benepar: {e}. Melanjutkan tanpa benepar parser.")
            self.use_benepar = False

    @staticmethod
    def safe_explain(tag: Optional[str]) -> str:
        """Retrieves explanation for tags via spacy.explain() with custom fallbacks

        for Universal Dependencies morphology and Penn Treebank phrase/clause
        tags.
        """
        if not tag:
            return "N/A"

        # Custom explanations for morphological features and constituent labels
        custom_glossary = {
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
        }

        if tag in custom_glossary:
            return custom_glossary[tag]

        # Call spacy.explain while suppressing undefined warnings
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            explanation = spacy.explain(tag)

        if explanation:
            return explanation

        return custom_glossary.get(
            tag, "Syntactic Constituent / Grammatical Label"
        )


    @staticmethod
    def map_syntactic_role(dep_label: str) -> str:
        """Maps dependency tags to traditional grammatical functions (S-P-O-K)."""
        roles = {
            "nsubj": "Subject (Subjek Pelaku)",
            "nsubjpass": "Passive Subject (Subjek Pasif)",
            "csubj": "Clausal Subject (Subjek Klausa)",
            "csubjpass": "Clausal Passive Subject",
            "ROOT": "Predicate / Root (Predikat Inti)",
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
            "compound": "Compound Word (Kata Majemuk)",
            "conj": "Conjunct (Unsur Koordinatif)",
            "cc": "Coordinating Conjunction (Kata Hubung)",
            "mark": "Marker / Subordinator (Penanda Anak Kalimat)",
            "punct": "Punctuation (Tanda Baca)",
            "poss": "Possessive Modifier (Penanda Kepemilikan)",
            "case": "Case Marker (Penanda Kasus / Preposisi)",
            "nummod": "Numeric Modifier (Penerang Bilangan)",
        }
        return roles.get(dep_label, "Modifier / Dependent Element")

    def _build_recursive_phrase_tree(
        self,
        nltk_tree: Tree,
        token_tracker: List[int],
        sent_tokens: List[Token],
    ) -> Dict[str, Any]:
        """Recursively converts NLTK Tree from Benepar into hierarchical AST-like JSON

        aligned with spaCy token indices.
        """
        # Base case: Leaf node (single word token)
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

        # Recursive step: traverse child subtrees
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

        # Categorize node type
        clause_labels = {"S", "SBAR", "SINV", "SQ", "SBARQ"}
        phrase_labels = {
            "NP",
            "VP",
            "PP",
            "ADJP",
            "ADVP",
            "WHNP",
            "WHPP",
            "WHADVP",
            "CONJP",
            "PRT",
            "INTJ",
            "FRAG",
            "PRN",
            "UCP",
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
                "end_token_id": end_tok.i + 1,  # slice exclusive end
            },
            "character_span": {
                "start": start_tok.idx,
                "end": end_tok.idx + len(end_tok.text),
            },
            "children": children,
        }

    def analyze_token(self, token: Token) -> Dict[str, Any]:
        """Analyzes Layer 1 (Lexical) and Layer 2 (Morphology) for a single token."""
        morph_dict = token.morph.to_dict()
        morph_detailed = {
            feature_name: {
                "value": feature_val,
                "explanation": self.safe_explain(feature_val),
            }
            for feature_name, feature_val in morph_dict.items()
        }

        return {
            "id": token.i,
            "surface_form": token.text,
            "lemma": token.lemma_,
            "character_offset": {
                "start": token.idx,
                "end": token.idx + len(token.text),
            },
            "pos": {
                "upos": token.pos_,
                "upos_explanation": self.safe_explain(token.pos_),
                "xpos": token.tag_,
                "xpos_explanation": self.safe_explain(token.tag_),
            },
            "morphology": morph_detailed,
        }

    def analyze(self, text: str) -> Dict[str, Any]:
        """Performs full Grammar Analysis (Layers 1 to 3) on the given text.

        Returns structured dictionary with tokens, dependency syntax, and
        hierarchical phrase trees.
        """
        if not text or not text.strip():
            return {"input_text": text, "sentences": []}

        doc: Doc = self.nlp(text)
        result = {"input_text": text, "sentences": []}

        for sent_idx, sent in enumerate(doc.sents):
            sent_tokens = list(sent)

            # Layer 1 & 2: Token Level
            tokens_data = [self.analyze_token(token) for token in sent_tokens]

            # Layer 3: Dependency Relations
            dependency_data = []
            for token in sent_tokens:
                dependency_data.append(
                    {
                        "token_id": token.i,
                        "token_text": token.text,
                        "head_id": token.head.i,
                        "head_text": token.head.text,
                        "dep_label": token.dep_,
                        "dep_explanation": self.safe_explain(token.dep_),
                        "syntactic_role": self.map_syntactic_role(token.dep_),
                    }
                )

            # Layer 3: Hierarchical Phrase Tree (Benepar AST)
            phrase_tree_root = None
            if self.use_benepar and hasattr(sent._, "parse_string"):
                try:
                    nltk_tree = Tree.fromstring(sent._.parse_string)
                    token_tracker = [0]
                    phrase_tree_root = self._build_recursive_phrase_tree(
                        nltk_tree, token_tracker, sent_tokens
                    )
                except Exception as e:
                    print(f"[Warning] Error parsing sentence tree: {e}")

            result["sentences"].append(
                {
                    "sentence_id": sent_idx,
                    "sentence_text": sent.text,
                    "tokens_layer_1_and_2": tokens_data,
                    "syntax_layer_3": {
                        "dependencies": dependency_data,
                        "hierarchical_phrase_tree": phrase_tree_root,
                    },
                }
            )

        return result
