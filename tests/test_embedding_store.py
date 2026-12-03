from hashlib import md5
import sys
import types
import unittest

import numpy as np

utils_stub = types.ModuleType("src.utils")
utils_stub.compute_mdhash_id = lambda content, prefix="": prefix + md5(content.encode()).hexdigest()
previous_utils = sys.modules.get("src.utils")
sys.modules["src.utils"] = utils_stub
try:
    from src.embedding_store import EmbeddingStore
finally:
    if previous_utils is None:
        del sys.modules["src.utils"]
    else:
        sys.modules["src.utils"] = previous_utils


class EmbeddingStoreTests(unittest.TestCase):
    def test_insert_embeddings_replaces_existing_vector(self):
        store = EmbeddingStore.__new__(EmbeddingStore)
        store.namespace = "chapter"
        store.hash_ids = []
        store.texts = []
        store.embeddings = []
        store.hash_id_to_text = {}
        store.hash_id_to_idx = {}
        store.text_to_hash_id = {}
        store._save_data = lambda: None

        store.insert_embeddings(["Book 1 | Chapter 1: Start"], [[1.0, 0.0]])
        store.insert_embeddings(["Book 1 | Chapter 1: Start"], [[0.0, 1.0]])

        self.assertEqual(len(store.hash_ids), 1)
        np.testing.assert_array_equal(store.embeddings[0], np.array([0.0, 1.0]))


if __name__ == "__main__":
    unittest.main()
