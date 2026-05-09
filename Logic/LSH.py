import numpy as np
import itertools
import random
import math


class MinHashLSH:
    def __init__(self, documents, num_hashes):
        """
        Initialize the MinHashLSH

        Parameters
        ----------
        documents : list of str
            The input documents for similarity analysis.
        num_hashes : int
            Number of hashes for mini-hashing.
        """
        self.documents = documents
        self.num_hashes = num_hashes
        # Prepare random hash functions: (a * x + b) % mod
        self.mod = (1 << 32) - 5  # a large prime
        self.hash_params = [(random.randint(1, self.mod - 1),
                             random.randint(0, self.mod - 1))
                            for _ in range(num_hashes)]

    def shingle_document(self, document, k=2):
        """
        Convert a document into a set of shingles.

        Parameters
        ----------
        document : str
            The input document.
        k : int
            The size of each shingle.

        Returns
        ----------
        set
            A set of shingles.
        """
        shingles = set()
        # For character shingles, slide window of length k over the string
        if len(document) < k:
            shingles.add(document)
        else:
            for i in range(len(document) - k + 1):
                shingle = document[i:i + k]
                shingles.add(shingle)
        return shingles

    def build_characteristic_matrix(self):
        """
        Build the characteristic matrix representing the presence of shingles in documents.

        Returns
        ----------
        numpy.ndarray
            The binary characteristic matrix (rows = shingles, cols = documents).
            Note: For efficiency, we might return a sparse representation,
            but here we return a dense boolean matrix.
        """
        # Get all unique shingles across all documents
        all_shingles = set()
        doc_shingle_sets = []
        for doc in self.documents:
            shingle_set = self.shingle_document(doc, k=2)
            doc_shingle_sets.append(shingle_set)
            all_shingles.update(shingle_set)
        # Map shingle to row index
        shingle_to_idx = {shingle: idx for idx, shingle in enumerate(all_shingles)}
        num_shingles = len(all_shingles)
        num_docs = len(self.documents)
        char_matrix = np.zeros((num_shingles, num_docs), dtype=bool)
        for doc_idx, shingle_set in enumerate(doc_shingle_sets):
            for shingle in shingle_set:
                row = shingle_to_idx[shingle]
                char_matrix[row, doc_idx] = True
        return char_matrix

    def min_hash_signature(self):
        """
        Perform Min-Hashing to generate hash signatures for documents.

        Returns
        ----------
        numpy.ndarray
            The Min-Hash signatures matrix of shape (num_hashes, num_documents).
        """
        # Build characteristic matrix (sparse representation: for each shingle, which docs contain it)
        # To avoid huge dense matrix, we work with shingle -> document indices mapping.
        # First, get shingle sets per document and mapping of shingles to documents.
        doc_shingles = [self.shingle_document(doc, k=2) for doc in self.documents]
        # For each shingle, set of document ids containing it
        shingle_to_docs = {}
        for doc_id, shingles in enumerate(doc_shingles):
            for shingle in shingles:
                shingle_to_docs.setdefault(shingle, set()).add(doc_id)
        # For each hash function, we need to compute min hash value for each document.
        # We'll treat each shingle as having a hash value: hash(shingle) = (a * x + b) % mod
        # For each document, signature[hash_idx][doc] = min_{shingle in doc} hash(shingle)
        # Optimization: for each hash function, iterate over shingles and update min for docs.
        num_docs = len(self.documents)
        signature = np.full((self.num_hashes, num_docs), float('inf'), dtype=np.uint32)
        # Precompute hash values for each shingle for each hash function
        shingle_list = list(shingle_to_docs.keys())
        # For each shingle, compute its hash values for all functions
        hash_vals = np.zeros((self.num_hashes, len(shingle_list)), dtype=np.uint32)
        for i, (a, b) in enumerate(self.hash_params):
            for j, shingle in enumerate(shingle_list):
                # Convert shingle string to integer (use built-in hash, but better to use polynomial)
                # Using Python's hash but may be negative; we'll use a simple polynomial:
                x = sum(ord(c) * (31 ** idx) for idx, c in enumerate(shingle)) % self.mod
                h = (a * x + b) % self.mod
                hash_vals[i, j] = h
        # Now for each hash function, for each shingle, update documents that contain it
        for i in range(self.num_hashes):
            for j, shingle in enumerate(shingle_list):
                h = hash_vals[i, j]
                docs_containing = shingle_to_docs[shingle]
                for doc_id in docs_containing:
                    if h < signature[i, doc_id]:
                        signature[i, doc_id] = h
        # In case a document has no shingles (empty), set to max hash
        signature[signature == float('inf')] = self.mod - 1
        return signature

    def lsh_buckets(self, signature, bands=10, rows_per_band=10):
        """
        Group documents into Locality-Sensitive Hashing (LSH) buckets based on Min-Hash signatures.

        Parameters
        ----------
        signature : numpy.ndarray
            Min-Hash signatures for documents, shape (num_hashes, num_documents).
        bands : int
            Number of bands for LSH.
        rows_per_band : int
            Number of rows per band.

        Returns
        ----------
        dict
            A dictionary mapping bucket IDs to lists of document indices.
        """
        assert bands * rows_per_band == self.num_hashes, "bands * rows_per_band must equal num_hashes"
        buckets = {}
        num_docs = signature.shape[1]
        # For each band, take rows_per_band rows and create a tuple of hashes as bucket key
        for band in range(bands):
            start_row = band * rows_per_band
            end_row = start_row + rows_per_band
            band_signature = signature[start_row:end_row, :]  # shape (rows_per_band, num_docs)
            for doc_id in range(num_docs):
                # Create bucket key as tuple of hash values for this band
                bucket_key = tuple(band_signature[:, doc_id])
                # Optionally add band index to avoid collisions across bands
                full_key = (band, bucket_key)
                if full_key not in buckets:
                    buckets[full_key] = []
                buckets[full_key].append(doc_id)
        # Remove buckets with only one document (no near duplicates)
        buckets = {k: v for k, v in buckets.items() if len(v) > 1}
        return buckets

    def perform_lsh(self):
        """
        Perform the entire Locality-Sensitive Hashing (LSH) process.

        Returns
        ----------
        dict
            A dictionary mapping bucket IDs to lists of document indices.
        """
        num_bands = 25
        # Ensure rows_per_band * bands = num_hashes (if not, adjust num_bands)
        rows_per_band = self.num_hashes // num_bands
        if rows_per_band * num_bands != self.num_hashes:
            # Adjust: find closest divisor
            for b in range(self.num_hashes, 0, -1):
                if self.num_hashes % b == 0:
                    num_bands = b
                    rows_per_band = self.num_hashes // num_bands
                    break
        signature = self.min_hash_signature()
        ans = self.lsh_buckets(signature, num_bands, rows_per_band)
        return ans

    def jaccard_score(self, first_set, second_set):
        """
        Calculate jaccard score for two sets.

        Parameters
        ----------
        first_set : set
            Set of first shingled document.
        second_set : set
            Set of second shingled document.

        Returns
        ----------
        float
            Jaccard score.
        """
        if not first_set and not second_set:
            return 1.0
        intersection = len(first_set.intersection(second_set))
        union = len(first_set.union(second_set))
        return intersection / union if union > 0 else 0.0

    def jaccard_similarity_test(self, buckets, all_documents):
        """
        Test your near duplicate detection code based on jaccard similarity.

        Parameters
        ----------
        buckets : dict
            A dictionary mapping bucket IDs to lists of document indices.
        all_documents : list
            The input documents for similarity analysis.
        """
        correct_near_duplicates = 0
        all_near_duplicates = 0

        for bucket_id in buckets.keys():
            docs_in_this_bucket = buckets[bucket_id]
            unique_doc_ids = set(docs_in_this_bucket)
            if len(unique_doc_ids) > 1:
                combinations = list(itertools.combinations(unique_doc_ids, 2))
                for comb in combinations:
                    all_near_duplicates += 1

                    first_doc_id = comb[0]
                    second_doc_id = comb[1]

                    first_shingled_doc = self.shingle_document(all_documents[first_doc_id], 2)
                    second_shingled_doc = self.shingle_document(all_documents[second_doc_id], 2)

                    near_duplicated_jaccard_score = self.jaccard_score(first_shingled_doc, second_shingled_doc)
                    current_score = 0

                    for _ in range(5):
                        random_doc_id = first_doc_id
                        while random_doc_id == first_doc_id or random_doc_id == second_doc_id:
                            random_doc_id = random.randint(0, len(all_documents) - 1)
                        random_shingled_doc = self.shingle_document(all_documents[random_doc_id], 2)

                        random_jaccard_score = self.jaccard_score(first_shingled_doc, random_shingled_doc)

                        if near_duplicated_jaccard_score > random_jaccard_score:
                            current_score += 1

                    if current_score == 5:
                        correct_near_duplicates += 1

        # a good score is around 0.8
        print("your final score in near duplicate detection:", correct_near_duplicates / all_near_duplicates)


def main():
    # Example test with dummy documents
    documents = [
        "The quick brown fox jumps over the lazy dog",
        "The quick brown fox jumps over the lazy dog",
        "A different document that has nothing in common with the first one.",
        "The quick brown fox leaps over the lazy dog",
        "Another completely unrelated text here.",
    ]
    num_hashes = 100
    lsh = MinHashLSH(documents, num_hashes)
    buckets = lsh.perform_lsh()
    lsh.jaccard_similarity_test(buckets, documents)


if __name__ == '__main__':
    main()