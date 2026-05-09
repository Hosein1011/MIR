import math
from collections import Counter
from Logic.indexer import Indexes, Index_types, Index_reader


class Scorer:
    def __init__(self, index, number_of_documents):
        """
        Initializes the Scorer.

        Parameters
        ----------
        index : dict
            The inverted index with structure {term: {document_id: tf}}.
        number_of_documents : int
            The number of documents in the collection.
        """
        self.index = index
        self.idf = {}
        self.N = max(int(number_of_documents), 1)
        self._collection_frequencies = None
        self._collection_length = None
        self._prepare_collection_stats()

    def get_list_of_documents(self, query):
        """
        Returns a list of documents that contain at least one of the terms in the query.
        """
        doc_set = set()
        for term in query:
            if term in self.index:
                doc_set.update(self.index[term].keys())
        return list(doc_set)

    def get_idf(self, term):
        """
        Returns the inverse document frequency of a term.
        """
        if term in self.idf:
            return self.idf[term]
        df = len(self.index.get(term, {}))
        if df == 0:
            return 0.0
        # Standard IDF: log10(N / df) (smooth with +1 to avoid zero)
        idf = math.log10(self.N / df)
        self.idf[term] = idf
        return idf

    def get_query_tfs(self, query):
        """
        Returns the term frequencies of the terms in the query.
        """
        return Counter(query)

    def compute_scores_with_vector_space_model(self, query, method):
        """
        Compute scores with vector space model.
        method: string like 'ltn' or 'lnc' where:
            first char: tf weighting (n=natural, l=log)
            second char: idf weighting (n=none, t=idf)
            third char: normalization (n=none, c=cosine)
        Here we only implement the dot product (no cosine normalization across documents,
        but query normalization is done if asked).
        """
        query_tfs = self.get_query_tfs(query)
        # Determine document and query methods (same method used for both in this simple version)
        # If method contains '.' we can split, otherwise same for both.
        if '.' in method:
            doc_method, query_method = method.split('.')
        else:
            doc_method = query_method = method

        doc_scores = {}
        # Get candidate documents
        candidate_docs = self.get_list_of_documents(query)
        for doc_id in candidate_docs:
            score = self.get_vector_space_model_score(
                query, query_tfs, doc_id, doc_method, query_method
            )
            if score > 0:
                doc_scores[doc_id] = score
        # Sort descending
        sorted_scores = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        return dict(sorted_scores)

    def get_vector_space_model_score(
        self, query, query_tfs, document_id, document_method, query_method
    ):
        """
        Returns the Vector Space Model score of a document for a query.
        Computes sum over query terms of (doc_weight * query_weight).
        No final cosine normalization (assumes scores are comparable).
        """
        score = 0.0
        for term in set(query):
            # Document weight
            doc_tf = self.index.get(term, {}).get(document_id, 0)
            if doc_tf == 0:
                continue
            # Apply tf weighting
            doc_tf_weight = self._apply_tf(doc_tf, document_method[0] if len(document_method) > 0 else 'n')
            # Apply idf weighting if needed
            if len(document_method) > 1 and document_method[1] == 't':
                doc_weight = doc_tf_weight * self.get_idf(term)
            else:
                doc_weight = doc_tf_weight

            # Query weight
            query_tf = query_tfs.get(term, 0)
            query_tf_weight = self._apply_tf(query_tf, query_method[0] if len(query_method) > 0 else 'n')
            if len(query_method) > 1 and query_method[1] == 't':
                query_weight = query_tf_weight * self.get_idf(term)
            else:
                query_weight = query_tf_weight

            score += doc_weight * query_weight

        # Optional cosine normalization for query (if third char is 'c')
        if len(query_method) > 2 and query_method[2] == 'c':
            # Compute query norm
            query_vec = {}
            for term in set(query):
                q_tf = query_tfs.get(term, 0)
                q_tf_w = self._apply_tf(q_tf, query_method[0])
                if len(query_method) > 1 and query_method[1] == 't':
                    q_w = q_tf_w * self.get_idf(term)
                else:
                    q_w = q_tf_w
                query_vec[term] = q_w
            norm = math.sqrt(sum(w * w for w in query_vec.values()))
            if norm > 0:
                score /= norm
        return score

    def compute_socres_with_okapi_bm25(
        self, query, average_document_field_length, document_lengths
    ):
        """
        Compute scores with Okapi BM25.
        average_document_field_length: average length of documents (for the field).
        document_lengths: dict {doc_id: length_of_document_in_field}
        """
        scores = {}
        candidate_docs = self.get_list_of_documents(query)
        k1 = 1.5
        b = 0.75
        for doc_id in candidate_docs:
            score = self.get_okapi_bm25_score(
                query, doc_id, average_document_field_length, document_lengths, k1, b
            )
            if score > 0:
                scores[doc_id] = score
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return dict(sorted_scores)

    def get_okapi_bm25_score(
        self, query, document_id, average_document_field_length, document_lengths, k1=1.5, b=0.75
    ):
        """
        Returns the Okapi BM25 score of a document for a query.
        """
        score = 0.0
        dl = document_lengths.get(document_id, 0)
        if dl == 0:
            return 0.0
        for term in set(query):
            tf = self.index.get(term, {}).get(document_id, 0)
            if tf == 0:
                continue
            df = len(self.index.get(term, {}))
            # IDF formula from Robertson: idf = log((N - df + 0.5) / (df + 0.5) + 1)
            idf = math.log((self.N - df + 0.5) / (df + 0.5) + 1)
            # Term frequency component
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * (dl / average_document_field_length))
            score += idf * (numerator / denominator)
        return score

    def compute_scores_with_unigram_model(
        self, query, smoothing_method, document_lengths=None, alpha=0.5, lamda=0.5
    ):
        """
        Calculates scores for each document based on the unigram model.
        smoothing_method: 'naive', 'bayes', 'mixture'
        document_lengths: dict {doc_id: length_of_document_in_field} (required for naive/bayes)
        alpha: parameter for bayes (pseudo-count)
        lamda: parameter for mixture (interpolation weight)
        """
        scores = {}
        if document_lengths is None:
            document_lengths = {}
        candidate_docs = self.get_list_of_documents(query)
        for doc_id in candidate_docs:
            score = self.compute_score_with_unigram_model(
                query, doc_id, smoothing_method, document_lengths, alpha, lamda
            )
            if score > 0:
                scores[doc_id] = score
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return dict(sorted_scores)

    def compute_score_with_unigram_model(
        self, query, document_id, smoothing_method, document_lengths, alpha, lamda
    ):
        """
        Calculates the unigram score of a document for a query.
        Returns P(query | document) = ∏_{term in query} P(term | doc)
        """
        if not query:
            return 0.0

        # Prepare collection total for smoothing
        total_collection_tokens = self._collection_length
        if total_collection_tokens == 0:
            return 0.0

        doc_len = document_lengths.get(document_id, 0)
        if doc_len == 0 and smoothing_method != 'mixture':
            return 0.0

        log_prob = 0.0
        for term in set(query):
            tf = self.index.get(term, {}).get(document_id, 0)
            # Collection frequency
            cf = self._collection_frequencies.get(term, 0)
            # Probability of term in collection
            p_collection = cf / total_collection_tokens

            if smoothing_method == 'naive':
                # Maximum likelihood: tf / doc_len
                p = tf / doc_len if doc_len > 0 else 0.0
            elif smoothing_method == 'bayes':
                # Laplace (add-alpha) smoothing: (tf + alpha) / (doc_len + alpha * |V|)
                # We need vocabulary size. Use number of distinct terms in index.
                vocab_size = len(self.index)
                p = (tf + alpha) / (doc_len + alpha * vocab_size)
            elif smoothing_method == 'mixture':
                # Jelinek-Mercer: λ * P_ml + (1-λ) * P_collection
                p_ml = tf / doc_len if doc_len > 0 else 0.0
                p = lamda * p_ml + (1 - lamda) * p_collection
            else:
                raise ValueError("Unknown smoothing method")

            # Avoid log(0)
            if p <= 0:
                p = 1e-10
            log_prob += math.log(p)

        # Return the probability (exp of log) or the log score? Usually return probability.
        return math.exp(log_prob)

    def _apply_tf(self, tf, mode):
        """
        Apply term frequency (tf) weighting based on the specified mode.
        mode (str): 
            'n' (natural): tf
            'l' (logarithm): 1 + log10(tf) if tf > 0 else 0
        """
        if mode == 'n':
            return tf
        elif mode == 'l':
            return 1 + math.log10(tf) if tf > 0 else 0
        else:
            return tf  # default

    def _cosine_normalize(self, weights):
        """
        Normalize a vector of term weights using cosine normalization.
        weights: dict {term: weight}
        Returns a new dict with normalized weights.
        """
        norm = math.sqrt(sum(w * w for w in weights.values()))
        if norm == 0:
            return {term: 0.0 for term in weights}
        return {term: w / norm for term, w in weights.items()}

    def _prepare_collection_stats(self):
        """
        Compute and cache collection-wide statistics for the index.
        - _collection_frequencies: total term frequency for each term across all documents.
        - _collection_length: total number of term occurrences in the collection.
        """
        self._collection_frequencies = {}
        self._collection_length = 0
        for term, postings in self.index.items():
            total_tf = sum(postings.values())
            self._collection_frequencies[term] = total_tf
            self._collection_length += total_tf