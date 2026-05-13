from index_reader import Index_reader
from indexes_enum import Indexes, Index_types
import json
import os

class Metadata_index:
    def __init__(self, path='index/'):
        """
        Initializes the Metadata_index.

        Parameters
        ----------
        path : str
            The path to the indexes.
        """
        self.path = path
        self.documents = None           # Will hold list of document dicts
        self.metadata_index = None      # Will hold the computed metadata

    def read_documents(self, path):
        """
        Reads the documents from a JSON file.

        Parameters
        ----------
        path : str
            Path to the JSON file containing the documents.
        """
        with open(path, 'r', encoding='utf-8') as f:
            self.documents = json.load(f)

    def create_metadata_index(self):    
        """
        Creates the metadata index.
        """
        metadata_index = {}
        metadata_index['average_document_length'] = {
            'characters': self.get_average_document_field_length('characters'),
            'genres': self.get_average_document_field_length('genres'),
            'description': self.get_average_document_field_length('description')
        }
        metadata_index['document_count'] = len(self.documents)
        self.metadata_index = metadata_index
        return metadata_index

    def get_average_document_field_length(self, field_name):
        """
        Returns the average length of a specific field across all documents.

        Parameters
        ----------
        field_name : str
            The field to get the average length for (e.g., 'characters', 'genres', 'description').
        """
        total = 0
        count = len(self.documents)
        for doc in self.documents:
            value = doc.get(field_name, [])
            if isinstance(value, list):
                # List fields (characters, genres) – length is number of items
                total += len(value)
            elif isinstance(value, str):
                # Text field (description) – length is number of words
                total += len(value.split())
            # Ignore other types (should not happen)
        return total / count if count > 0 else 0

    def store_metadata_index(self, path):
        """
        Stores the metadata index to a file.

        Parameters
        ----------
        path : str
            The path to the directory where the indexes are stored.
        """
        if self.metadata_index is None:
            raise ValueError("Metadata index not created yet. Call create_metadata_index() first.")
        file_name = Indexes.DOCUMENTS.value + '_' + Index_types.METADATA.value + '_index.json'
        full_path = os.path.join(path, file_name)
        with open(full_path, 'w', encoding='utf-8') as file:
            json.dump(self.metadata_index, file, indent=4)


if __name__ == "__main__":
    # Example usage
    meta_index = Metadata_index('../../indexes/')
    meta_index.read_documents('../../preprocessed.json')   # adjust path as needed
    meta_index.create_metadata_index()
    meta_index.store_metadata_index('../../indexes/')