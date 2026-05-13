import string
from collections import deque
from typing import Callable, List, Tuple, Dict

class Snippet:
    """
    A class to generate relevant text snippets from documents based on a search query.
    
    It uses a single-pass sliding window with a 'lag' mechanism to ensure keywords
    at the very beginning and very end of documents are treated as potential centers.
    """

    def __init__(self, normalize_function: Callable, remove_stopword_function: Callable, number_of_words_on_each_side: int = 5):
        """
        Initialize the Snippet generator.

        Args:
            normalize_function (Callable): A function that takes a word and returns its stemmed/normalized version.
            remove_stopword_function (Callable): A function that takes a query string and returns a list of filtered tokens.
            number_of_words_on_each_side (int): Number of words to include to the left and right of a keyword.
        """
        self.number_of_words_on_each_side = number_of_words_on_each_side
        self.normalize = normalize_function
        self.remove_stopword = remove_stopword_function
        self.win_size = (2 * number_of_words_on_each_side) + 1

    def find_snippet(self, raw_doc: str, query: str) -> Tuple[str, List[str]]:
        """
        Main orchestrator for snippet generation.

        Parameters:
            raw_doc (str): The original document string.
            query (str): The user's search query string.

        Returns:
            final_snippet (str): The formatted snippet with '***' highlighting and '...' separators.
            not_exist_words (list): The list of words from the query that were not found in the document.
        """
        # Handle empty inputs
        if not raw_doc or not isinstance(raw_doc, str):
            return "", []
        if not query or not isinstance(query, str):
            # Return first few words of raw doc as snippet
            tokens = raw_doc.split()
            snippet = " ".join(tokens[:self.win_size])
            return snippet, []

        # Preprocess query: remove stopwords and normalize
        query_tokens = self.remove_stopword(query)  # expects list of tokens (already lowercased? depends on function)
        if isinstance(query_tokens, str):
            query_tokens = query_tokens.split()
        # Normalize each query token
        normalized_query = [self.normalize(tok) for tok in query_tokens if tok]
        query_set = set(normalized_query)

        # Tokenize raw document (preserve original for final snippet)
        doc_tokens = raw_doc.split()
        # Create normalized version of document tokens
        normalized_cache = [self.normalize(tok) for tok in doc_tokens]

        # Identify best windows
        best_windows = self._identify_best_windows(doc_tokens, normalized_cache, query_set)

        # Merge overlapping windows
        merged_windows = self._merge_windows(best_windows)

        # Build snippet text
        final_snippet = self._create_snippet_text(doc_tokens, normalized_cache, merged_windows, query_set)

        # Determine which query words were not found anywhere in the document
        found_terms = set()
        for idx, norm in enumerate(normalized_cache):
            if norm in query_set:
                found_terms.add(norm)
        not_exist_words = [q for q in normalized_query if q not in found_terms]
        # Return unique words (preserve order of first appearance in query)
        unique_not_exist = []
        for q in normalized_query:
            if q in not_exist_words and q not in unique_not_exist:
                unique_not_exist.append(q)

        return final_snippet, unique_not_exist

    def _identify_best_windows(self, doc_tokens: list, normalized_cache: list, query_set: set) -> List[Tuple[int, int]]:
        """
        Uses a sliding window to score the 'density' of query matches.
        
        Parameters:
            doc_tokens (list): List of original words from the document.
            normalized_cache (list): List of the same words, but normalized/stemmed.
            query_set (set): Set of normalized query stems.

        Returns:
            list: A list of (start_index, end_index) for the best windows found.
        """
        doc_len = len(doc_tokens)
        if doc_len == 0 or not query_set:
            return []

        # To handle windows at the very beginning and end, we allow windows that start before 0? 
        # Instead we slide the window such that the center can be near edges:
        # We'll consider all possible windows of size win_size, but if win_size > doc_len,
        # we just take the whole document as one window.
        if self.win_size >= doc_len:
            return [(0, doc_len - 1)]

        # Compute score for each window of length win_size
        scores = []
        # Precompute query_set membership for fast lookup
        is_query_term = [norm in query_set for norm in normalized_cache]

        # Sliding window sum
        window_sum = sum(is_query_term[:self.win_size])
        scores.append(window_sum)
        for i in range(1, doc_len - self.win_size + 1):
            window_sum = window_sum - is_query_term[i-1] + is_query_term[i+self.win_size-1]
            scores.append(window_sum)

        max_score = max(scores) if scores else 0
        # Collect all windows that achieve max_score
        best_windows = []
        for start in range(len(scores)):
            if scores[start] == max_score and max_score > 0:
                end = start + self.win_size - 1
                best_windows.append((start, end))

        # If no window has any query term, return empty (will fallback to first few words)
        return best_windows

    def _merge_windows(self, windows: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """
        Combines window ranges that overlap or touch.
        
        Parameters:
            windows (list): List of (start, end) index tuples.

        Returns:
            list: List of merged (start, end) index tuples.
        """
        if not windows:
            return []
        # Sort by start index
        windows.sort(key=lambda x: x[0])
        merged = []
        cur_start, cur_end = windows[0]
        for start, end in windows[1:]:
            if start <= cur_end + 1:  # overlapping or adjacent
                cur_end = max(cur_end, end)
            else:
                merged.append((cur_start, cur_end))
                cur_start, cur_end = start, end
        merged.append((cur_start, cur_end))
        return merged

    def _create_snippet_text(self, doc_tokens: list, normalized_cache: list, 
                             merged_windows: List[Tuple[int, int]], query_set: set) -> str:
        """
        Constructs the final formatted snippet string.
        
        Parameters:
            doc_tokens (list): Original document tokens.
            normalized_cache (list): Stemmed document tokens.
            merged_windows (list): Merged (start, end) indices.
            query_set (set): Normalized query stems.

        Returns:
            str: The final snippet with highlights and ellipses. 
                example: "The ***wizard*** went to ***Hogwarts.*** The ***wizard*** loved magic."
        """
        if not doc_tokens:
            return ""

        # If no windows found (i.e., no query term in doc), take first win_size words
        if not merged_windows:
            end_idx = min(self.win_size, len(doc_tokens))
            snippet_tokens = doc_tokens[:end_idx]
            # No highlighting, no ellipses
            return " ".join(snippet_tokens)

        snippet_parts = []
        for idx, (start, end) in enumerate(merged_windows):
            # Extract tokens for this window (original form)
            window_tokens = doc_tokens[start:end+1]
            norm_window = normalized_cache[start:end+1]
            # Highlight tokens that are in query_set
            highlighted = []
            for orig, norm in zip(window_tokens, norm_window):
                if norm in query_set:
                    highlighted.append(f"***{orig}***")
                else:
                    highlighted.append(orig)
            snippet_parts.append(" ".join(highlighted))

        # Join with ellipses
        final_snippet = " ... ".join(snippet_parts)
        return final_snippet