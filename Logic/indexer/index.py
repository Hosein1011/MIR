import time
import os
import json
import copy
from .indexes_enum import Indexes


class Index:
    def __init__(self, preprocessed_documents: list):
        self.preprocessed_documents = preprocessed_documents
        self.index = {
            Indexes.DOCUMENTS.value: self.index_documents(),
            Indexes.CHARACTERS.value: self.index_characters(),
            Indexes.GENRES.value: self.index_genres(),
            Indexes.DESCRIPTIONS.value: self.index_descriptions(),
        }

    def index_documents(self):
        current_index = {}
        for doc in self.preprocessed_documents:
            doc_id = doc.get('id')
            if doc_id:
                current_index[doc_id] = doc
        return current_index

    def index_characters(self):
        index = {}
        for doc in self.preprocessed_documents:
            doc_id = doc.get('id')
            if not doc_id:
                continue
            characters = doc.get('characters', [])
            if not isinstance(characters, list):
                characters = [characters] if characters else []
            term_counts = {}
            for c in characters:
                if c:
                    term_counts[c] = term_counts.get(c, 0) + 1
            for term, count in term_counts.items():
                index.setdefault(term, {})[doc_id] = count
        return index

    def index_genres(self):
        index = {}
        for doc in self.preprocessed_documents:
            doc_id = doc.get('id')
            if not doc_id:
                continue
            genres = doc.get('genres', [])
            if not isinstance(genres, list):
                genres = [genres] if genres else []
            term_counts = {}
            for g in genres:
                if g:
                    term_counts[g] = term_counts.get(g, 0) + 1
            for term, count in term_counts.items():
                index.setdefault(term, {})[doc_id] = count
        return index

    def index_descriptions(self):
        current_index = {}
        for doc in self.preprocessed_documents:
            doc_id = doc.get('id')
            if not doc_id:
                continue
            desc = doc.get('description', '')
            if not isinstance(desc, str):
                desc = ''
            tokens = desc.split()
            term_counts = {}
            for t in tokens:
                if t:
                    term_counts[t] = term_counts.get(t, 0) + 1
            for term, count in term_counts.items():
                current_index.setdefault(term, {})[doc_id] = count
        return current_index

    # def get_posting_list(self, word: str, index_type: str):
    #     try:
    #         # index_type can be: 'documents', 'characters', 'genres', 'description'
    #         # or the integer enum value; we handle both.
    #         if isinstance(index_type, str):
    #             key = index_type
    #         else:
    #             # map from old integer to string if needed
    #             mapping = {1: 'documents', 2: 'characters', 3: 'genres', 4: 'description'}
    #             key = mapping.get(index_type, index_type)
    #         inv_index = self.index.get(key, {})
    #         if word in inv_index:
    #             return list(inv_index[word].keys())
    #         else:
    #             return []
    #     except Exception:
    #         return []
    
    def get_posting_list(self, word: str, index_type: str):
        """
    Returns the full posting list for a term as {doc_id: tf}.
        """
        try:
            if isinstance(index_type, str):
                key = index_type
            else:
                mapping = {1: 'documents', 2: 'characters', 3: 'genres', 4: 'description'}
                key = mapping.get(index_type, index_type)
                inv_index = self.index.get(key, {})
            return inv_index.get(word, {})   # Return dict, not list
        except Exception:
            return {}    

    def add_document_to_index(self, document: dict):
        doc_id = document.get('id')
        if not doc_id:
            return

        # Documents
        self.index[Indexes.DOCUMENTS.value][doc_id] = document

        # Characters
        chars = document.get('characters', [])
        if not isinstance(chars, list):
            chars = [chars] if chars else []
        counts = {}
        for c in chars:
            if c:
                counts[c] = counts.get(c, 0) + 1
        for term, cnt in counts.items():
            self.index[Indexes.CHARACTERS.value].setdefault(term, {})[doc_id] = cnt

        # Genres
        genres = document.get('genres', [])
        if not isinstance(genres, list):
            genres = [genres] if genres else []
        counts = {}
        for g in genres:
            if g:
                counts[g] = counts.get(g, 0) + 1
        for term, cnt in counts.items():
            self.index[Indexes.GENRES.value].setdefault(term, {})[doc_id] = cnt

        # Descriptions
        desc = document.get('description', '')
        if not isinstance(desc, str):
            desc = ''
        tokens = desc.split()
        counts = {}
        for t in tokens:
            if t:
                counts[t] = counts.get(t, 0) + 1
        for term, cnt in counts.items():
            self.index[Indexes.DESCRIPTIONS.value].setdefault(term, {})[doc_id] = cnt

    def remove_document_from_index(self, document_id: str):
        # Documents
        if document_id in self.index[Indexes.DOCUMENTS.value]:
            del self.index[Indexes.DOCUMENTS.value][document_id]

        # Characters
        idx_char = self.index[Indexes.CHARACTERS.value]
        for term in list(idx_char.keys()):
            if document_id in idx_char[term]:
                del idx_char[term][document_id]
                if not idx_char[term]:
                    del idx_char[term]

        # Genres
        idx_gen = self.index[Indexes.GENRES.value]
        for term in list(idx_gen.keys()):
            if document_id in idx_gen[term]:
                del idx_gen[term][document_id]
                if not idx_gen[term]:
                    del idx_gen[term]

        # Descriptions
        idx_desc = self.index[Indexes.DESCRIPTIONS.value]
        for term in list(idx_desc.keys()):
            if document_id in idx_desc[term]:
                del idx_desc[term][document_id]
                if not idx_desc[term]:
                    del idx_desc[term]

    # ---------- The following methods are unchanged from your original structure ----------
    def delete_dummy_keys(self, index_before_add, index, key):
        if len(index_before_add[index][key]) == 0:
            del index_before_add[index][key]

    def check_if_key_exists(self, index_before_add, index, key):
        if not index_before_add[index].__contains__(key):
            index_before_add[index].setdefault(key, {})

    def check_add_remove_is_correct(self):
        dummy_document = {
            'id': '100',
            'characters': ['sandman', 'robin'],
            'genres': ['mystery', 'crime'],
            'description': 'good'
        }

        index_before_add = copy.deepcopy(self.index)
        self.add_document_to_index(dummy_document)
        index_after_add = copy.deepcopy(self.index)

        if index_after_add[Indexes.DOCUMENTS.value]['100'] != dummy_document:
            print('Add is incorrect, document')
            return

        self.check_if_key_exists(index_before_add, Indexes.CHARACTERS.value, 'sandman')
        if (set(index_after_add[Indexes.CHARACTERS.value]['sandman']).difference(set(index_before_add[Indexes.CHARACTERS.value]['sandman']))
                != {dummy_document['id']}):
            print('Add is incorrect, sandman')
            return

        self.check_if_key_exists(index_before_add, Indexes.CHARACTERS.value, 'robin')
        if (set(index_after_add[Indexes.CHARACTERS.value]['robin']).difference(set(index_before_add[Indexes.CHARACTERS.value]['robin']))
                != {dummy_document['id']}):
            print('Add is incorrect, robin')
            return

        self.check_if_key_exists(index_before_add, Indexes.GENRES.value, 'mystery')
        if (set(index_after_add[Indexes.GENRES.value]['mystery']).difference(set(index_before_add[Indexes.GENRES.value]['mystery']))
                != {dummy_document['id']}):
            print('Add is incorrect, mystery')
            return

        self.check_if_key_exists(index_before_add, Indexes.GENRES.value, 'crime')
        if (set(index_after_add[Indexes.GENRES.value]['crime']).difference(set(index_before_add[Indexes.GENRES.value]['crime']))
                != {dummy_document['id']}):
            print('Add is incorrect, crime')
            return

        self.check_if_key_exists(index_before_add, Indexes.DESCRIPTIONS.value, 'good')
        if (set(index_after_add[Indexes.DESCRIPTIONS.value]['good']).difference(set(index_before_add[Indexes.DESCRIPTIONS.value]['good']))
                != {dummy_document['id']}):
            print('Add is incorrect, good')
            return

        self.delete_dummy_keys(index_before_add, Indexes.CHARACTERS.value, 'sandman')
        self.delete_dummy_keys(index_before_add, Indexes.CHARACTERS.value, 'robin')
        self.delete_dummy_keys(index_before_add, Indexes.GENRES.value, 'mystery')
        self.delete_dummy_keys(index_before_add, Indexes.GENRES.value, 'crime')
        self.delete_dummy_keys(index_before_add, Indexes.DESCRIPTIONS.value, 'good')

        print('Add is correct')

        self.remove_document_from_index('100')
        index_after_remove = copy.deepcopy(self.index)

        if index_after_remove == index_before_add:
            print('Remove is correct')
        else:
            print('Remove is incorrect')

    def store_index(self, path: str = './indexes/', index_name: str = None):
        if not os.path.exists(path):
            os.makedirs(path)

        if index_name not in ['documents', 'characters', 'genres', 'description']:
            raise ValueError('Invalid index name. Choose from: documents, characters, genres, description')

        # Map index_name to the correct enum key
        if index_name == 'documents':
            key = Indexes.DOCUMENTS.value
        elif index_name == 'characters':
            key = Indexes.CHARACTERS.value
        elif index_name == 'genres':
            key = Indexes.GENRES.value
        elif index_name == 'description':
            key = Indexes.DESCRIPTIONS.value

        data = self.index[key]
        file_path = os.path.join(path, f'{index_name}_index.json')
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load_index(self, path: str):
        for name, key in [('documents', Indexes.DOCUMENTS.value),
                          ('characters', Indexes.CHARACTERS.value),
                          ('genres', Indexes.GENRES.value),
                          ('description', Indexes.DESCRIPTIONS.value)]:
            file_path = os.path.join(path, f'{name}_index.json')
            if os.path.exists(file_path):
                with open(file_path, 'r', encoding='utf-8') as f:
                    self.index[key] = json.load(f)

    def check_if_index_loaded_correctly(self, index_type: str, loaded_index: dict):
        print('comparing indexes')
        return self.index[index_type] == loaded_index

def check_if_indexing_is_good(self, index_type: str, check_word: str = 'good'):
    start = time.time()
    docs = []
    for document in self.preprocessed_documents:
        if index_type not in document or document[index_type] is None:
            continue
        
        if index_type == 'description':
            if check_word in document['description']:
                docs.append(document['id'])
        else:
            for field in document[index_type]:
                if check_word in field:
                    docs.append(document['id'])
                    break
        
        if len(docs) == 3:
            break
    
    brute_force_time = time.time() - start
    
    start = time.time()
    posting_list = self.get_posting_list(check_word, index_type)
    implemented_time = time.time() - start
    
    print('Brute force time: ', brute_force_time)
    print('Implemented time: ', implemented_time)
    
    if set(docs).issubset(set(posting_list)):
        print('Indexing is correct')
        if implemented_time < brute_force_time:
            print('Indexing is good')
            return True
        else:
            print('Indexing is bad')
            return False
    else:
        print('Indexing is wrong')
        return False


def main():
    import json
    try:
        with open('preprocessed.json', 'r', encoding='utf-8') as f:
            docs = json.load(f)
    except FileNotFoundError:
        print("Preprocessed file not found. Run preprocessor first.")
        return

    idx = Index(docs)
    idx.check_add_remove_is_correct()
    for t in ['description', 'characters', 'genres']:
        print(f"\nChecking {t} index with word 'good':")
        idx.check_if_indexing_is_good(t, 'good')
    idx.store_index(path='./indexes/', index_name='documents')
    idx.store_index(path='./indexes/', index_name='characters')
    idx.store_index(path='./indexes/', index_name='genres')
    idx.store_index(path='./indexes/', index_name='description')
    print("\nIndexes stored in './indexes/'.")


if __name__ == '__main__':
    main()