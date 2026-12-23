"""Base functionality"""

import re
from typing import Union
from collections.abc import Mapping
from types import ModuleType
from dataclasses import dataclass, field
from inspect import ismodule
import os

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.validation import check_is_fitted

from py2store import LocalTextStore, cached_keys, lazyprop, KvReader
from py2store import add_ipython_key_completions, filt_iter

from grub.util import clamp_n


def grub(search_store, query, n=10):
    search_store = get_py_files_store(search_store)
    search = grubber(search_store, n=n)
    return search(query)


def grubber(search_store: Mapping, n=10):
    """Computes a TF-IDF model and a KNN model for a search store."""
    knn = NearestNeighbors(n_neighbors=n, metric="cosine")
    searcher = TextFilesSearcher(search_store, knn=knn).fit()
    searcher.search_store = search_store
    return searcher


def get_py_files_store(spec):
    """The ``.py`` files of a package, of a folder, or the one file of a module.

    Keys are file paths relative to the folder.

    >>> import grub, grub.util
    >>> list(get_py_files_store(grub.util))
    ['util.py']
    >>> {'base.py', 'util.py'} <= set(get_py_files_store(grub))
    True
    """
    if ismodule(spec):
        folder, filename = os.path.split(spec.__file__)
        if filename.endswith(".py") and filename != "__init__.py":
            store = LocalTextStore(os.path.join(folder, "{}.py"), max_levels=0)
            return filt_iter(store, filt={filename})
        spec = folder
    if isinstance(spec, str):
        if spec.endswith(".py"):
            if spec.endswith("__init__.py"):
                spec = spec[: -len("__init__.py")]
            else:
                raise ValueError(
                    f"You provided an individual module. "
                    f"Must be a package module: {spec}"
                )
        if not spec.endswith(os.path.sep):
            spec = spec + os.path.sep
        spec = LocalTextStore(spec + "{}.py")
    return spec


camelcase_p = re.compile(
    r"""
    # Find words in a string. Order matters!
    [A-Z]+(?=[A-Z][a-z]) |  # All upper case before a capitalized word
    [A-Z]?[a-z]+ |  # Capitalized words / all lower case
    [A-Z]+ |  # All upper case
    \d+  # Numbers  TODO: Might want to drop that.
""",
    re.VERBOSE,
)


def camelcase_and_underscore_tokenizer(string):
    """
    >>> print(*camelcase_and_underscore_tokenizer('thereIsSomething i_wanted toShow'))
    there is something i wanted to show
    """
    return list(map(str.lower, camelcase_p.findall(string)))


_name_p = re.compile(r"[A-Za-z]+|\d+")


def _words_and_names(string):
    """The words of ``string``, and each camelCase name whole after its words.

    A name is so found by a word in it, and by the name typed in any case.

    >>> print(*_words_and_names('push get_file and getUserName to GitHub'))
    push get file and get user name getusername to git hub github
    """
    tokens = []
    for name in _name_p.findall(string):
        words = camelcase_and_underscore_tokenizer(name)
        tokens += words if len(words) == 1 else [*words, name.lower()]
    return tokens


def _tfidf_vectorizer(tokenizer=camelcase_and_underscore_tokenizer, **kwargs):
    """A ``TfidfVectorizer`` that splits documents and queries with ``tokenizer``."""
    if (
        tokenizer is camelcase_and_underscore_tokenizer
        and kwargs.get("analyzer", "word") == "word"
        and kwargs.get("ngram_range", (1, 1)) == (1, 1)
    ):
        # In n-grams, a name next to its own words would come between a phrase's words.
        tokenizer = _words_and_names
        # It needs the case to split on, and lowers the words itself.
        kwargs.setdefault("lowercase", False)
    return TfidfVectorizer(tokenizer=tokenizer, token_pattern=None, **kwargs)


def _query_vector(vectorizer, query):
    """The vector of ``query``, in which a name that the documents have is kept whole.

    Its words alone (``content`` and ``type`` of ``ContentType``) are common ones, and would
    outweigh the name. A name that no document has is searched by its words.
    """
    is_ours = getattr(vectorizer, "tokenizer", None) is _words_and_names
    if is_ours and isinstance(query, str):
        vocabulary = getattr(vectorizer, "vocabulary_", ())  # none before it is fit

        def as_indexed(match):
            name = match[0].lower()
            return name if name in vocabulary else match[0]

        query = _name_p.sub(as_indexed, query)
    return vectorizer.transform([query])


def _nearest(knn, fv):
    """``(scores, indices)`` of the documents nearest to ``fv``, at most as many as fitted."""
    n = clamp_n(knn.n_neighbors, knn.n_samples_fit_)
    (scores, *_), (idx, *_) = knn.kneighbors(fv, n_neighbors=n)
    return scores, idx


class SearchStoreMixin(KvReader):
    store_attr = "search_store"

    def __getitem__(self, k):
        return getattr(self, self.store_attr).__getitem__(k)

    def __iter__(self):
        return getattr(self, self.store_attr).__iter__()

    def __contains__(self, k) -> bool:
        return getattr(self, self.store_attr).__contains__(k)

    def __len__(self) -> int:
        return getattr(self, self.store_attr).__len__()


class StoreMixin(SearchStoreMixin):
    store_attr = "store"


# @add_ipython_key_completions  # TODO: Not working: Make it work
class SearchStore(StoreMixin):
    """Build a search index for anything (that is given a mapping interface with string values).

    A store is anything with a ``collections.Mapping`` interface.
    Typically, a store's backend comes from local files or data-base wrapped into a mapping
    (see ``py2store`` for tools to do that!).
    For testing purposes though, we'll use a ``dict`` here:

    >>> store = {
    ... "Nelson Mandela": "The greatest glory in living lies not in never falling, but in rising every time we fall.",
    ... "Walt Disney": "The way to get started is to quit talking and begin doing.",
    ... "Steve Jobs": "Your time is limited, so don't waste it living someone else's life."
    ... }
    >>> search = SearchStore(store, n_neighbors=2)  # our store is small, so need to restrict our result size to less
    >>> list(search('living'))
    ['Steve Jobs', 'Nelson Mandela']

    A ``SearchStore`` instance is picklable.

    >>> import pickle
    >>> unserialized_search = pickle.loads(pickle.dumps(search))
    >>> list(unserialized_search('living'))
    ['Steve Jobs', 'Nelson Mandela']

    """

    _state_attrs = ("keys_array", "tfidf", "knn")

    def __init__(
        self, store, n_neighbors: int = 10, tokenizer=camelcase_and_underscore_tokenizer
    ) -> None:
        """Index store (values) and provide a search functionality for it.

        :param store: The collection that should be indexed for search.
            A store is anything with a ``collections.Mapping`` interface.
            Typically, a store's backend comes from local files or data-base wrapped into a mapping
            (see ``py2store`` for tools to do that!).
            If given as a string, it will be considered to be a file path and given to
            ``py2store.LocalTextStore`` to make a store.
        :param n_neighbors: The number search results to provide
        :param tokenizer: The function to apply to store (string) values to get an iterable of tokens.
            It is these tokens that are used both as the vocabulary for the queries and to represent searched values.
        """
        if isinstance(store, str):
            store = LocalTextStore(store)
        self.store = store

        self.tfidf = _tfidf_vectorizer(tokenizer)
        self.tfidf.fit(raw_documents=self.store.values())

        self.keys_array = np.array(list(self.store), dtype=object)

        doc_vecs = self.tfidf.fit_transform(self.store.values())
        self.n_neighbors = n_neighbors
        self.knn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine").fit(
            doc_vecs
        )

    def __getstate__(self):
        return {attr: getattr(self, attr) for attr in self._state_attrs}

    def __setstate__(self, d):
        for attr in self._state_attrs:
            setattr(self, attr, d[attr])

    def __call__(self, query):
        _, idx = _nearest(self.knn, _query_vector(self.tfidf, query))
        return self.keys_array[idx]

    def __getitem__(self, k):
        return self.store.__getitem__(k)


class DfltSearchStore(Mapping):
    def __iter__(self):
        yield from ()

    def __len__(self) -> int:
        return 0

    def __contains__(self) -> bool:
        return False

    def __getitem__(self, item):
        raise KeyError("DfltSearchStore is not meant to be used")


class TfidfKnnFitMixin:
    _is_fit = False

    def set_search_store(
        self, search_store
    ):  # TODO: override setter with this function
        self.search_store = search_store
        assert isinstance(self.search_store, Mapping), "Your store isn't a Mapping"
        return self.fit_knn()

    def fit_knn(self):
        """Fit the knn model"""
        self.knn.fit(self.fvs())
        return self

    def fit_tfidf(self, learn_store=None, error_callback=None):
        """Fit the tfidf model"""
        if learn_store is None:
            learn_store = self.search_store
        keys_fit_on_ = []
        raw_documents = iterate_values_and_accumulate_non_error_keys(
            learn_store, cache_keys_here=keys_fit_on_, error_callback=error_callback
        )
        self.tfidf.fit(raw_documents=raw_documents)
        self.tfidf.keys_fit_on_ = keys_fit_on_
        return self

    def fit(self, learn_store=None):
        """Fit all models of pipeline, i.e. making a search index."""
        s = self.fit_tfidf(learn_store).fit_knn()
        self._is_fit = True
        return s

    def is_fit(self):
        return self._is_fit


# search_store and
@dataclass
class TfidfKnnSearcher(SearchStoreMixin, TfidfKnnFitMixin):
    search_store: Mapping = field(default_factory=DfltSearchStore)
    tfidf: TfidfVectorizer = field(default_factory=TfidfVectorizer)
    knn: NearestNeighbors = field(
        default_factory=lambda: NearestNeighbors(n_neighbors=10, metric="cosine")
    )

    def __getattr__(self, attr):
        """Delegate method to wrapped store if not part of wrapper store methods"""
        return getattr(self.search_store, attr)

    @lazyprop
    def keys_array(self):
        return np.array(list(self.search_store), dtype=object)

    @property
    def n_neighbors(self):
        return self.knn.n_neighbors

    def fvs(self, error_callback=None):
        """The feature vectors for the search_store"""
        if hasattr(self.search_store, "keys_cache"):
            return self.tfidf
        else:
            keys_cache = []
            search_documents = iterate_values_and_accumulate_non_error_keys(
                self.search_store,
                cache_keys_here=keys_cache,
                error_callback=error_callback,
            )
            fvs = self.tfidf.fit_transform(search_documents)
            self.search_store = cached_keys(self.search_store, keys_cache=keys_cache)
            return fvs

    # def fit(self, learn_store, ):
    def __call__(self, query):
        if not self.is_fit():
            self.fit()
        _, idx = _nearest(self.knn, _query_vector(self.tfidf, query))
        # # equivalently:
        # fv = self.query_to_fv(query)
        # idx, scores = self.fv_to_idx_and_score(fv)
        return self.keys_array[idx]

    def docs_to_fvs(self, docs) -> None:
        self.tfidf.transform(docs)

    def query_to_fv(self, query):
        return _query_vector(self.tfidf, query)[0]

    def fv_to_idx_and_scores(self, fv):
        scores, idx = _nearest(self.knn, [fv])
        return idx, scores

    _state_attrs = ("keys_array", "tfidf", "knn")

    def __getstate__(self):
        return {attr: getattr(self, attr) for attr in self._state_attrs}

    def __setstate__(self, d):
        for attr in self._state_attrs:
            setattr(self, attr, d[attr])


# The default ``tfidf`` of the searchers below, which stands for grub's own tokenizer
_DFLT_TOKENS = r"\w"


@dataclass
class TextFilesSearcherBase(TfidfKnnSearcher):
    """``tfidf`` is a vectorizer, or the pattern (string or compiled) of a token."""

    search_store: str | Mapping = field(default_factory=DfltSearchStore)
    tfidf: TfidfVectorizer | str = _DFLT_TOKENS

    def __post_init__(self):
        if isinstance(self.search_store, str):
            self.search_store = LocalTextStore(self.search_store)
        self._ensure_vectorizer()

    def _ensure_vectorizer(self):
        if isinstance(self.tfidf, str) and self.tfidf == _DFLT_TOKENS:
            self.tfidf = _tfidf_vectorizer()
        elif isinstance(self.tfidf, str):
            self.tfidf = TfidfVectorizer(token_pattern=self.tfidf)
        elif isinstance(self.tfidf, re.Pattern):
            self.tfidf = _tfidf_vectorizer(self.tfidf.findall)


@dataclass
class CodeSearcherBase(TextFilesSearcherBase):
    search_store: str | Mapping | ModuleType = field(default_factory=DfltSearchStore)

    def __post_init__(self):
        self.search_store = get_py_files_store(self.search_store)
        self._ensure_vectorizer()


def iterate_values_and_accumulate_non_error_keys(
    store, cache_keys_here: list, errors_caught=Exception, error_callback=None
):
    for k in store:
        try:
            v = store[k]
            cache_keys_here.append(k)
            yield v
        except errors_caught as err:
            if error_callback is not None:
                error_callback(store, k, err)


# TODO: These do no more than their bases. Refactor.
class TextFilesSearcher(TextFilesSearcherBase):
    """Fittable Text searcher with fitters"""


class CodeSearcher(CodeSearcherBase):
    """Text searcher with fitters"""
