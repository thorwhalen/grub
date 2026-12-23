"""Tests for grub's modern search API."""

import re
import numpy as np
import pytest

import grub
from grub import (
    Searcher,
    SearchResult,
    SearchResults,
    chunk_store,
    chunk_text,
    html_to_text,
    to_store,
)
from grub.cli import main, run
from grub.util import best_snippet, clamp_n, simple_tokenizer

# A small, well-separated corpus: each doc is about a different topic.
DOCS = {
    "python": "Python is a popular high level programming language for general use.",
    "guitar": "A guitar is a musical instrument with six strings played by hand.",
    "coffee": "Coffee is a hot drink brewed from roasted ground coffee beans.",
    "garden": "A garden grows vegetables flowers and herbs in rich healthy soil.",
}

# A picklable embedding function so the semantic backend can be exercised in
# CI without the heavy optional sentence-transformers dependency.
_VOCAB = (
    "python programming language guitar musical instrument strings "
    "coffee drink beans garden vegetables flowers soil"
).split()


def toy_embed(texts):
    """Bag-of-words embedding over a fixed vocabulary (module-level => picklable)."""
    rows = []
    for text in texts:
        words = set(text.lower().split())
        rows.append([1.0 if w in words else 0.0 for w in _VOCAB])
    return np.array(rows, dtype="float32")


# -- the facade -------------------------------------------------------------


def test_grub_with_query_returns_results():
    results = grub.grub(DOCS, "a musical instrument with strings")
    assert isinstance(results, SearchResults)
    assert results.keys[0] == "guitar"


def test_grub_without_query_returns_searcher():
    searcher = grub.grub(DOCS)
    assert isinstance(searcher, Searcher)
    assert searcher("hot drink brewed from beans").keys[0] == "coffee"


def test_grub_reuses_an_existing_searcher():
    searcher = grub.grub(DOCS)
    assert grub.grub(searcher) is searcher


def test_search_alias():
    results = grub.search(DOCS, "growing vegetables and flowers")
    assert results.keys[0] == "garden"


# -- source adapters --------------------------------------------------------


def test_source_list_of_strings():
    searcher = grub.grub(["apple pie recipe", "car engine repair", "apple orchard"])
    assert set(searcher) == {"0", "1", "2"}
    assert searcher("juicy apple fruit").keys[0] in {"0", "2"}


def test_source_key_value_pairs():
    store = to_store([("k1", "hello world"), ("k2", "goodbye world")])
    assert store == {"k1": "hello world", "k2": "goodbye world"}


def test_source_directory(tmp_path):
    (tmp_path / "logging.md").write_text("configure the log level and handlers")
    (tmp_path / "database.md").write_text("connection pooling and retry strategy")
    (tmp_path / "binary.bin").write_bytes(b"\x00\x01\x02\xff")
    searcher = grub.grub(str(tmp_path))
    assert "logging.md" in searcher
    assert "binary.bin" not in searcher  # undecodable files are skipped
    assert searcher("how do I set the log level").keys[0] == "logging.md"


def test_source_directory_extension_filter(tmp_path):
    (tmp_path / "a.py").write_text("import os")
    (tmp_path / "b.txt").write_text("plain text")
    store = to_store(str(tmp_path), extensions=[".py"])
    assert set(store) == {"a.py"}


def test_source_glob(tmp_path):
    (tmp_path / "one.md").write_text("first markdown document")
    (tmp_path / "two.md").write_text("second markdown document")
    (tmp_path / "skip.txt").write_text("not markdown")
    store = to_store(str(tmp_path / "*.md"))
    assert len(store) == 2


def test_source_path_format(tmp_path):
    (tmp_path / "alpha.txt").write_text("alpha content")
    (tmp_path / "beta.txt").write_text("beta content")
    store = to_store(str(tmp_path / "{}.txt"))
    assert set(store) == {"alpha.txt", "beta.txt"}


def test_source_module():
    searcher = grub.grub(grub)
    assert len(searcher) > 0
    hit = searcher("turn anything into a searchable store").keys[0]
    assert hit.endswith(".py")


def test_bad_source_raises():
    with pytest.raises(FileNotFoundError):
        to_store("/definitely/not/a/real/path/xyz")
    with pytest.raises(TypeError):
        to_store(12345)


# -- results ----------------------------------------------------------------


def test_search_result_fields():
    results = grub.grub(DOCS, "musical instrument")
    top = results[0]
    assert isinstance(top, SearchResult)
    assert top.key == "guitar"
    assert 0 < top.score <= 1
    assert "instrument" in top.snippet


def test_search_results_helpers():
    results = grub.grub(DOCS, "musical instrument", n=4)
    assert results.keys[0] == "guitar"
    assert len(results.scores) == len(results)
    assert results.as_dict()["guitar"] == results[0].score
    assert "guitar" in results.show()
    assert "guitar" in repr(results)


def test_n_results_is_respected_and_clamped():
    assert len(grub.grub(DOCS, "anything", n=2)) == 2
    # Asking for more than the corpus holds should not error.
    assert len(grub.grub(DOCS, "anything", n=999)) == len(DOCS)


# -- backends ---------------------------------------------------------------


def test_tfidf_is_the_default():
    searcher = grub.grub(DOCS)
    assert searcher.backend.method == "tfidf"


def test_semantic_with_custom_embed():
    searcher = grub.grub(DOCS, method="semantic", embed=toy_embed)
    assert searcher.backend.method == "semantic"
    assert searcher("musical instrument strings").keys[0] == "guitar"


def test_hybrid_with_custom_embed():
    searcher = grub.grub(DOCS, method="hybrid", embed=toy_embed)
    assert searcher.backend.method == "hybrid"
    assert searcher("coffee beans drink").keys[0] == "coffee"


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        grub.grub(DOCS, method="quantum")


@pytest.mark.parametrize("method", ["tfidf", "semantic", "hybrid"])
def test_every_method_ranks_the_obvious_match_first(method):
    searcher = grub.grub(DOCS, method=method, embed=toy_embed)
    assert searcher("vegetables flowers soil garden").keys[0] == "garden"


# -- chunking ---------------------------------------------------------------


def test_chunk_text():
    assert chunk_text("abcdefghij", size=4, overlap=1) == ["abcd", "defg", "ghij", "j"]
    assert chunk_text("short", size=100) == ["short"]


def test_chunk_store_splits_long_values():
    store = chunk_store({"big": "abcdef", "small": "xy"}, size=3, overlap=0)
    assert set(store) == {"big#0", "big#1", "small"}


def test_searcher_with_chunking():
    long_doc = "padding " * 50 + "the secret keyword is platypus " + "padding " * 50
    searcher = grub.grub({"doc": long_doc}, chunk=120)
    assert len(searcher) > 1  # the document was split
    assert searcher("platypus").keys[0].startswith("doc#")


# -- persistence ------------------------------------------------------------


def test_save_and_load(tmp_path):
    path = str(tmp_path / "index.grub")
    grub.grub(DOCS).save(path)
    loaded = Searcher.load(path)
    assert isinstance(loaded, Searcher)
    assert loaded("hot drink brewed from beans").keys[0] == "coffee"


def test_save_and_load_semantic(tmp_path):
    path = str(tmp_path / "sem.grub")
    grub.grub(DOCS, method="semantic", embed=toy_embed).save(path)
    loaded = Searcher.load(path)
    assert loaded("musical instrument strings").keys[0] == "guitar"


# -- utilities --------------------------------------------------------------


def test_simple_tokenizer():
    assert simple_tokenizer("Hello, World!") == ["hello", "world"]


def test_clamp_n():
    assert clamp_n(10, 3) == 3
    assert clamp_n(0, 100) == 1
    assert clamp_n(5, 100) == 5


def test_best_snippet():
    doc = "Intro paragraph.\nThe quick brown fox jumps.\nUnrelated tail."
    assert best_snippet(doc, "quick brown fox") == "The quick brown fox jumps."


def test_html_to_text():
    assert html_to_text("<h1>Hi</h1><p>there</p>") == "Hi there"
    assert html_to_text("<style>.a{}</style><p>only this</p>") == "only this"


# -- cli --------------------------------------------------------------------


def test_cli_run_prints_results(tmp_path, capsys):
    (tmp_path / "doc.md").write_text("configure the log level here")
    run(str(tmp_path), "configure log level")
    out = capsys.readouterr().out
    assert "doc.md" in out


def test_cli_run_with_snippets(tmp_path, capsys):
    (tmp_path / "doc.md").write_text("the snippet keyword aardvark appears here")
    run(str(tmp_path), "aardvark", snippets=True)
    assert "aardvark" in capsys.readouterr().out


def test_cli_main_entry_point(tmp_path, capsys):
    (tmp_path / "doc.md").write_text("hello from the cli main entry point")
    assert main([str(tmp_path), "cli", "entry", "point"]) == 0
    assert "doc.md" in capsys.readouterr().out


def test_cli_bad_source_exits_nonzero():
    with pytest.raises(SystemExit):
        run("/no/such/path/at/all", "query")


# -- backward compatibility -------------------------------------------------


def test_legacy_search_store_still_works():
    from grub import SearchStore

    store = {
        "cats": "the cat sat quietly on the soft warm mat",
        "dogs": "the dog ran fast across the wide green field",
    }
    search = SearchStore(store, n_neighbors=2)
    assert list(search("cat"))[0] == "cats"


def test_legacy_grubber_still_works():
    from grub import grubber

    store = {f"d{i}": f"document number {i} about topic {i}" for i in range(5)}
    searcher = grubber(store, n=3)
    assert len(searcher("topic 2")) == 3


# -- code: names, modules, small stores --------------------------------------

CODE = {
    "camel": "def getUserName(): pass",
    "snake": "def set_file_path(): pass",
    "other": "import os",
}


def test_words_inside_camel_case_names_are_found():
    for query in ("user name", "userName", "user_name"):
        results = grub.grub(CODE, query)
        assert results.keys[0] == "camel" and results.scores[0] > 0, query


@pytest.mark.parametrize("method", ["tfidf", "hybrid"])
@pytest.mark.parametrize("query", ["github", "GitHub", "GITHUB", "git hub"])
def test_a_camel_case_name_is_found_in_any_case(query, method):
    docs = {"git": "Push the code to GitHub", "py": "import NumPy", "tea": "Hot tea"}
    kwargs = {"embed": toy_embed} if method == "hybrid" else {}
    results = grub.grub(docs, query, method=method, **kwargs)
    assert results.keys[0] == "git" and results.scores[0] > 0


def _search_store(docs):
    return grub.SearchStore(docs, n_neighbors=len(docs))


def _text_files_searcher(docs, **kwargs):
    from grub.base import NearestNeighbors, TextFilesSearcher

    knn = NearestNeighbors(n_neighbors=len(docs), metric="cosine")
    return TextFilesSearcher(docs, knn=knn, **kwargs)


def _ranked(docs):
    return lambda query: grub.grub(docs, query).keys


@pytest.mark.parametrize("searcher", [_search_store, _text_files_searcher, _ranked])
def test_a_name_comes_before_the_words_it_is_made_of(searcher):
    docs = {
        "words": "the type of the content, the content of a type, type and content",
        "name": "a class ContentType with a value, a header, a parser, and many methods",
        "other": "nothing of the kind",
    }
    search = searcher(docs)
    assert search("ContentType")[0] == search("contenttype")[0] == "name"
    assert search("TypeContent")[0] == "words"  # no document has this name


def test_other_analyzers_still_get_lower_case_text():
    from grub.backends import TfidfBackend

    backend = TfidfBackend(analyzer="char", ngram_range=(3, 3))
    assert backend.index(["Hello World", "tea"]).scores("HELLO")[0] > 0


@pytest.mark.parametrize(
    "kwargs, query",
    [
        ({"analyzer": str.split}, "GitHub"),
        ({"analyzer": "char", "ngram_range": (3, 6), "lowercase": False}, "GitHub"),
        ({"ngram_range": (2, 2)}, "to github"),
        ({"ngram_range": (1, 2)}, "to github"),
    ],
)
def test_the_options_of_the_vectorizer_keep_their_meaning(kwargs, query):
    from grub.backends import TfidfBackend

    backend = TfidfBackend(**kwargs).index(["push to GitHub now", "a github b"])
    scores = backend.scores(query)
    assert scores[0] > scores[1]


def test_a_vectorizer_of_your_own_needs_no_tokenizer():
    from sklearn.feature_extraction.text import TfidfVectorizer

    class Vectorizer:
        def __init__(self):
            self._vectorizer = TfidfVectorizer()
            self.fit = self._vectorizer.fit
            self.fit_transform = self._vectorizer.fit_transform
            self.transform = self._vectorizer.transform

    searcher = _text_files_searcher({"a": "one two", "b": "three"}, tfidf=Vectorizer())
    assert searcher("three")[0] == "b"


def test_the_objects_of_a_module_of_one_file():
    import grub.util
    from grub.pycode import pyobj_semantics_dict

    semantics = pyobj_semantics_dict(grub.util)  # keyed by (file, line)
    assert grub.util.__file__ in {filepath for filepath, _ in semantics}
    assert any("clamp_n" in text for text in semantics.values())


def test_a_tokenizer_of_your_own_still_gets_lower_case_text():
    results = grub.grub({"a": "Alpha", "b": "Beta"}, "ALPHA", tokenizer=str.split)
    assert results.keys[0] == "a" and results.scores[0] > 0


def test_a_module_of_one_file_is_that_file():
    import json
    import json.decoder

    from grub import CodeSearcher

    assert list(to_store(json.decoder)) == ["decoder.py"]
    assert "class JSONDecoder" in to_store(json.decoder)["decoder.py"]
    assert {"decoder.py", "encoder.py"} <= set(to_store(json))
    assert list(CodeSearcher(json.decoder)("decode")) == ["decoder.py"]


@pytest.mark.parametrize("name", ["SearchStore", "TextFilesSearcher", "CodeSearcher"])
def test_legacy_searchers_split_names_into_words(name):
    searcher = getattr(grub, name)(CODE)
    assert searcher("user name")[0] == "camel"
    assert searcher("filePath")[0] == "snake"


def test_legacy_grub_function_searches_by_word():
    from grub import base

    assert base.grub(CODE, "file path", n=1)[0] == "snake"


@pytest.mark.parametrize("pattern", [r"[a-z]+", re.compile(r"[a-z]+")])
def test_legacy_searchers_take_a_token_pattern(pattern):
    from grub import TextFilesSearcher

    searcher = TextFilesSearcher(CODE, tfidf=pattern)
    assert searcher("import")[0] == "other"
    assert "getusername" in searcher.tfidf.vocabulary_


@pytest.mark.parametrize("name", ["SearchStore", "TextFilesSearcher", "CodeSearcher"])
def test_legacy_searchers_return_what_a_small_store_holds(name):
    searcher = getattr(grub, name)(CODE)
    assert searcher.n_neighbors == 10
    assert sorted(searcher("path")) == sorted(CODE)


def test_a_restored_search_store_returns_what_a_small_store_holds():
    import pickle

    searcher = pickle.loads(pickle.dumps(grub.SearchStore(CODE)))
    assert sorted(searcher("path")) == sorted(CODE)
