import re
import string
import json
import csv
import os

try:
    import nltk
    from nltk.stem import PorterStemmer, WordNetLemmatizer
except Exception:
    nltk = None
    PorterStemmer = None
    WordNetLemmatizer = None


class Preprocessor:
    def __init__(self, custom_stopwords_path=None):
        """
        Initialize the preprocessor, compile patterns, load components, etc.
        """
        # If no path provided, use stopwords.txt from project root
        if custom_stopwords_path is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            custom_stopwords_path = os.path.join(base_dir, '..', 'stopwords.txt')

        pattern = r'\S*http\S*|\S*www\S*|\S+\.ir\S*|\S+\.com\S*|\S+\.org\S*|\S*@\S*'
        self.url_pattern = re.compile(pattern, flags=re.IGNORECASE)
        self.punct_table = str.maketrans('', '', string.punctuation)

        self.stopwords = set()
        try:
            with open(custom_stopwords_path, 'r', encoding='utf-8') as f:
                for line in f:
                    word = line.strip().lower()
                    if word:
                        self.stopwords.add(word)
        except FileNotFoundError:
            self.stopwords = set()

        # --- NLTK setup with automatic download ---
        if nltk is not None:
            try:
                # Check if wordnet is already available
                nltk.data.find('corpora/wordnet')
            except LookupError:
                # Download wordnet quietly (no GUI, no output)
                nltk.download('wordnet', quiet=True)
            # Optional: download punkt for tokenization (not strictly needed but safe)
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                nltk.download('punkt', quiet=True)

            self.stemmer = PorterStemmer() if PorterStemmer is not None else None
            self.lemmatizer = WordNetLemmatizer() if WordNetLemmatizer is not None else None
        else:
            self.stemmer = None
            self.lemmatizer = None

        self._word_re = re.compile(r"\b\w+\b", flags=re.UNICODE)

    def preprocess_text(self, text: str) -> str:
        """
        Apply preprocessing pipeline to a single text document.
        """
        if text is None:
            return ""

        text = str(text).lower()
        text = self.url_pattern.sub(" ", text)
        text = text.translate(self.punct_table)
        tokens = self._word_re.findall(text)
        tokens = self.remove_stopwords(tokens)
        tokens = [self.normalize(token) for token in tokens]
        tokens = [token for token in tokens if token]
        return " ".join(tokens)

    def remove_stopwords(self, text: list) -> list:
        """
        Remove stopwords from the text.
        """
        if text is None:
            return []

        if isinstance(text, str):
            text = text.split()

        return [token for token in text if token and token.lower() not in self.stopwords]

    def normalize(self, word: str) -> str:
        """
        Normalize the text by stemming, lemmatization, etc.

        Parameters
        ----------
        word : str
            The word to be normalized.

        Returns
        -------
        str
            The normalized word.
        """
        if not word:
            return ""

        word = word.lower()

        if self.lemmatizer is not None:
            try:
                word = self.lemmatizer.lemmatize(word)
            except LookupError:
                # WordNet still missing – skip lemmatization
                pass
            except Exception:
                pass

        if self.stemmer is not None:
            try:
                word = self.stemmer.stem(word)
            except Exception:
                pass

        return word

    def preprocess_many(self, documents: list) -> list:
        """
        Apply preprocessing pipeline to a list of documents.
        """
        if documents is None:
            return []
        return [self.preprocess_text(doc) for doc in documents]


def preprocess_docs(docs: list):
    """
    Apply preprocessing to specific fields in a list of documents in-place.
    
    Args:
        docs (list): List of document dictionaries to preprocess
        
    Returns:
        None: Modifies the input list in-place
    
    Notes:
        Preprocesses the following fields: title, description, author
        Handles both string and list field types
    """
    preprocessor = Preprocessor()

    for doc in docs:
        if not isinstance(doc, dict):
            continue

        for field in ["title", "description", "author"]:
            if field not in doc or doc[field] is None:
                continue

            value = doc[field]

            if isinstance(value, list):
                doc[field] = [preprocessor.preprocess_text(v) for v in value if v is not None]
            else:
                doc[field] = preprocessor.preprocess_text(value)


def csv_to_json(csv_file_path, json_file_path):
    """
    Convert a CSV file to JSON format with specific field mapping.
    
    Args:
        csv_file_path (str): Path to the input CSV file
        json_file_path (str): Path where the output JSON file will be saved
        
    Returns:
        None: Writes output directly to JSON file
    
    Notes:
        Maps CSV fields to JSON structure including:
        - id (from bookId)
        - title, author, description
        - genres, characters, languages (split by commas)
        - publish_date, num_pages, avg_rating
    """
    def split_field(value):
        if value is None:
            return []
        if isinstance(value, list):
            return [x.strip() for x in value if str(x).strip()]
        value = str(value).strip()
        if not value:
            return []
        return [x.strip() for x in value.split(',') if x.strip()]

    def to_int(value):
        try:
            return int(float(value))
        except Exception:
            return None

    def to_float(value):
        try:
            return float(value)
        except Exception:
            return None

    docs = []
    with open(csv_file_path, 'r', encoding='utf-8', newline='') as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            doc = {
                "id": row.get("bookId", row.get("id")),
                "title": row.get("title", ""),
                "author": row.get("author", ""),
                "description": row.get("description", ""),
                "genres": split_field(row.get("genres", "")),
                "characters": split_field(row.get("characters", "")),
                "languages": split_field(row.get("language", row.get("languages", ""))),
                "publish_date": row.get("publish_date", row.get("publication_date", "")),
                "num_pages": to_int(row.get("num_pages", row.get("pages", ""))),
                "avg_rating": to_float(row.get("avg_rating", row.get("rating", ""))),
            }
            docs.append(doc)

    with open(json_file_path, 'w', encoding='utf-8') as json_file:
        json.dump(docs, json_file, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    csv_to_json('top_3000_rated_books.csv', 'crawled.json')

    json_file_path = 'crawled.json'
    with open(json_file_path, "r", encoding='utf-8') as file:
        docs = json.load(file)

    preprocess_docs(docs)

    with open('preprocessed.json', "w", encoding='utf-8') as file:
        file.write(json.dumps(docs, ensure_ascii=False, indent=2))