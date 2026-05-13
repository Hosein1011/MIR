import pickle
import os
from collections import Counter

class SpellCorrection:
    def __init__(self, all_documents=None, load_path=None, save_path=None):
        """
        Initialize the SpellCorrection

        Parameters
        ----------
        all_documents : list of str, optional
            The input documents used to build the vocabulary.
        load_path : str, optional
            Path to load precomputed data from.
        save_path : str, optional
            Path to save computed data to.
        """
        if load_path and os.path.exists(load_path):
            self.load(load_path)
        elif all_documents is not None:
            self.all_k_gram_words, self.word_counter = self.k_gramming_and_counting(all_documents)
            if save_path:
                self.save(save_path)
        else:
            self.all_k_gram_words = {}
            self.word_counter = {}

    def k_gram_word(self, word, k=2):
        """
        Convert a word into a set of k-grams with boundary markers.

        Parameters
        ----------
        word : str
            The input word.
        k : int
            The size of each k-gram.

        Returns
        -------
        set
            A set of k-grams.
        """
        if not word:
            return set()
        # Add start and end markers
        padded = '^' + word.lower() + '$'
        kgrams = set()
        for i in range(len(padded) - k + 1):
            kgrams.add(padded[i:i+k])
        return kgrams

    def jaccard_score(self, first_set, second_set):
        """
        Calculate jaccard score.

        Parameters
        ----------
        first_set : set
            First set of k-grams.
        second_set : set
            Second set of k-grams.

        Returns
        -------
        float
            Jaccard score.
        """
        if not first_set and not second_set:
            return 1.0
        intersection = len(first_set.intersection(second_set))
        union = len(first_set.union(second_set))
        return intersection / union if union > 0 else 0.0

    def k_gramming_and_counting(self, all_documents):
        """
        k-grams all words of the corpus and count TF of each word.

        Parameters
        ----------
        all_documents : list of str
            The input documents (raw text or preprocessed space-separated tokens).

        Returns
        -------
        all_k_gram_words : dict
            A dictionary from words to their k-grams sets.
        word_counter : dict
            A dictionary from words to their TFs (frequency in corpus).
        """
        all_k_gram_words = {}
        word_counter = Counter()

        try:
            for doc in all_documents:
                if not isinstance(doc, str):
                    continue
                # Tokenize: split by whitespace
                tokens = doc.lower().split()
                for token in tokens:
                    if not token:
                        continue
                    # Count word frequency
                    word_counter[token] += 1
                    # Compute k-grams for this word (only once per word)
                    if token not in all_k_gram_words:
                        all_k_gram_words[token] = self.k_gram_word(token, k=2)
        except Exception as e:
            print(f"Error during k-gramming: {e}")
            # Return empty on error
            return {}, {}

        return all_k_gram_words, dict(word_counter)

    def save(self, path):
        """
        Save the k-grams data and word counter to a file.
        """
        try:
            data = {
                'all_k_gram_words': self.all_k_gram_words,
                'word_counter': self.word_counter
            }
            with open(path, 'wb') as f:
                pickle.dump(data, f)
        except Exception as e:
            print(f"Error saving spell correction data: {e}")

    def load(self, path):
        """
        Load the shingle data and word counter from a file.
        """
        try:
            with open(path, 'rb') as f:
                data = pickle.load(f)
                self.all_k_gram_words = data['all_k_gram_words']
                self.word_counter = data['word_counter']
        except Exception as e:
            print(f"Error loading spell correction data: {e}")
            self.all_k_gram_words = {}
            self.word_counter = {}

    def find_nearest_words(self, word):
        """
        Find correct form of a misspelled word.

        Parameters
        ----------
        word : str
            The misspelled word.

        Returns
        -------
        list of str
            5 nearest words (or fewer if not enough candidates).
        """
        if not word or not self.all_k_gram_words:
            return []

        word = word.lower()
        word_grams = self.k_gram_word(word, k=2)

        # If no k-grams (empty word), return empty list
        if not word_grams:
            return []

        candidates = []
        # Compute Jaccard similarity with every word in vocabulary
        for vocab_word, vocab_grams in self.all_k_gram_words.items():
            jacc = self.jaccard_score(word_grams, vocab_grams)
            if jacc > 0.0:  # any overlap
                candidates.append((vocab_word, jacc))

        # Sort by Jaccard descending, then by normalized TF descending (popularity)
        # Normalized TF: count / max_count (smooth to avoid division by zero)
        if self.word_counter:
            max_tf = max(self.word_counter.values()) if self.word_counter else 1
        else:
            max_tf = 1

        def score_candidate(candidate):
            jacc = candidate[1]
            tf = self.word_counter.get(candidate[0], 0)
            norm_tf = tf / max_tf if max_tf > 0 else 0
            # Weighted combination: Jaccard dominates, TF breaks ties
            return (jacc, norm_tf)

        candidates.sort(key=score_candidate, reverse=True)

        # Return top 5 words (or all if less)
        top5 = [c[0] for c in candidates[:5]]
        return top5

    def spell_check(self, query):
        """
        Find correct form of a misspelled query.

        Parameters
        ----------
        query : str
            The misspelled query (a string of words).

        Returns
        -------
        str
            Correct form of the query.
        """
        if not query or not isinstance(query, str):
            return ""

        words = query.lower().split()
        corrected_words = []

        for w in words:
            if not w:
                corrected_words.append('')
                continue
            # Check if word exists in vocabulary (exact match)
            if w in self.word_counter:
                corrected_words.append(w)
            else:
                # Find nearest candidates
                nearest = self.find_nearest_words(w)
                if nearest:
                    # Choose the most frequent one
                    best_word = max(nearest, key=lambda x: self.word_counter.get(x, 0))
                    corrected_words.append(best_word)
                else:
                    # No candidate, keep original
                    corrected_words.append(w)

        return " ".join(corrected_words)