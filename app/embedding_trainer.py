import hashlib
import json
import math
import re
from collections import Counter

try:
    import faiss
except ImportError:
    class _NumpyIndexFlatIP:
        def __init__(self, dim):
            self.dim = dim
            self.vectors = np.empty((0, dim), dtype=np.float32)

        def add(self, vectors):
            vectors = np.asarray(vectors, dtype=np.float32)
            if vectors.ndim == 1:
                vectors = vectors.reshape(1, -1)
            self.vectors = np.vstack([self.vectors, vectors])

        def search(self, queries, k):
            queries = np.asarray(queries, dtype=np.float32)
            if queries.ndim == 1:
                queries = queries.reshape(1, -1)
            scores = queries @ self.vectors.T if len(self.vectors) else np.zeros((len(queries), 0), dtype=np.float32)
            if scores.shape[1] == 0:
                return np.empty((len(queries), 0), dtype=np.float32), np.empty((len(queries), 0), dtype=np.int64)
            k = min(k, scores.shape[1])
            idx = np.argpartition(-scores, kth=k-1, axis=1)[:, :k]
            part = np.take_along_axis(scores, idx, axis=1)
            order = np.argsort(-part, axis=1)
            return np.take_along_axis(part, order, axis=1), np.take_along_axis(idx, order, axis=1)

    class _FaissCompat:
        IndexFlatIP = _NumpyIndexFlatIP

        @staticmethod
        def normalize_L2(matrix):
            matrix = np.asarray(matrix, dtype=np.float32)
            if matrix.ndim == 1:
                matrix = matrix.reshape(1, -1)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            matrix /= norms

        @staticmethod
        def write_index(index, path):
            np.save(path + '.npy', index.vectors)

        @staticmethod
        def read_index(path):
            arr = np.load(path + '.npy')
            index = _NumpyIndexFlatIP(arr.shape[1])
            index.add(arr)
            return index

    faiss = _FaissCompat()
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class MedicalTextDataset(Dataset):
    """Совместимость с прежним интерфейсом. Используется редко."""

    def __init__(self, texts, vocab=None, max_length=512):
        self.texts = texts
        self.vocab = vocab or {}
        self.max_length = max_length
        self.unk_token = 0
        self.pad_token = 1

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        words = self.tokenize_text(text)[: self.max_length]
        ids = [self.vocab.get(word, self.unk_token) for word in words]
        ids.extend([self.pad_token] * (self.max_length - len(ids)))
        return torch.tensor(ids, dtype=torch.long)

    @staticmethod
    def tokenize_text(text):
        if not text or not isinstance(text, str):
            return []
        text = re.sub(r"\s+", " ", text.lower()).strip()
        return re.findall(r"\b[\w-]+\b", text)


class PositionalEncoding(nn.Module):
    """Оставлено для обратной совместимости."""

    def __init__(self, d_model, dropout=0.1, max_len=512):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class MedicalTransformer(nn.Module):
    """Легкая заглушка для сохранения совместимости старого API."""

    def __init__(self, vocab_size, embedding_dim=384, hidden_dim=512, num_layers=2, num_heads=4, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=1)
        self.norm = nn.LayerNorm(embedding_dim)

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        mask = (input_ids != 1).unsqueeze(-1)
        x = x * mask
        denom = mask.sum(dim=1).clamp_min(1)
        return self.norm(x.sum(dim=1) / denom)


class MedicalEmbeddingModel:
    """Быстрые эмбеддинги без обучения: hashing + TF-IDF + char n-grams."""

    def __init__(self, vocab_size=50000, embedding_dim=512, hidden_dim=512, max_length=512):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.embedding_dim = int(embedding_dim)
        self.max_length = int(max_length)
        self.vocab = {"[UNK]": 0, "[PAD]": 1}
        self.vocab_size = vocab_size
        self.unk_token = 0
        self.pad_token = 1
        self.num_documents = 0
        self.idf_vector = np.ones(self.embedding_dim, dtype=np.float32)

    @staticmethod
    def tokenize_text(text):
        if not text or not isinstance(text, str):
            return []
        text = re.sub(r"\s+", " ", text.lower()).strip()
        return re.findall(r"\b[\w-]+\b", text)

    def _char_ngrams(self, text, min_n=3, max_n=5):
        compact = re.sub(r"\s+", " ", (text or "").lower().strip())
        if len(compact) < min_n:
            return []
        grams = []
        for n in range(min_n, max_n + 1):
            grams.extend(compact[i : i + n] for i in range(max(0, len(compact) - n + 1)))
        return grams

    @staticmethod
    def _stable_hash(token):
        digest = hashlib.blake2b(token.encode("utf-8", errors="ignore"), digest_size=8).digest()
        return int.from_bytes(digest, "little", signed=False)

    def _iter_features(self, text):
        words = self.tokenize_text(text)[: self.max_length]
        grams = self._char_ngrams(" ".join(words[:128]))
        for token in words:
            yield f"w:{token}"
        for gram in grams:
            yield f"c:{gram}"

    def build_vocab_from_chunks(self, chunks_data, min_freq=2):
        """Строим статистику DF/IDF по hashed-признакам."""
        self.num_documents = max(1, len(chunks_data))
        df = np.zeros(self.embedding_dim, dtype=np.int32)
        word_freq = Counter()

        for chunk in chunks_data:
            text = chunk.get("text", "")
            words = self.tokenize_text(text)
            word_freq.update(words)
            seen = set()
            for feature in self._iter_features(text):
                seen.add(self._stable_hash(feature) % self.embedding_dim)
            for idx in seen:
                df[idx] += 1

        self.idf_vector = (np.log((1 + self.num_documents) / (1 + df)) + 1.0).astype(np.float32)

        self.vocab = {"[UNK]": self.unk_token, "[PAD]": self.pad_token}
        for word, freq in word_freq.most_common(self.vocab_size - 2):
            if freq < min_freq:
                continue
            self.vocab[word] = len(self.vocab)
        self.vocab_size = len(self.vocab)

    def train_model(self, chunks_data, epochs=1, batch_size=64, learning_rate=0.001):
        """Оставлено для совместимости. Обучение не требуется."""
        print("⚡ Обучение пропущено: используется безобучаемая embedding-схема (быстрее и стабильнее).")
        return self

    def augment_batch(self, batch):
        return batch

    def create_negative_batch(self, batch):
        return batch.flip(0)

    def text_to_ids(self, text):
        words = self.tokenize_text(text)[: self.max_length]
        ids = [self.vocab.get(word, self.unk_token) for word in words]
        ids.extend([self.pad_token] * (self.max_length - len(ids)))
        return torch.tensor(ids, dtype=torch.long).unsqueeze(0)

    def _vectorize_text(self, text):
        vector = np.zeros(self.embedding_dim, dtype=np.float32)
        tf_counter = Counter()
        for feature in self._iter_features(text):
            idx = self._stable_hash(feature) % self.embedding_dim
            tf_counter[idx] += 1

        if not tf_counter:
            return vector

        for idx, freq in tf_counter.items():
            vector[idx] = 1.0 + math.log(freq)

        vector *= self.idf_vector
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector /= norm
        return vector

    def encode(self, texts, batch_size=128):
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        batches = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            matrix = np.vstack([self._vectorize_text(text) for text in batch]).astype(np.float32)
            batches.append(matrix)
        result = np.vstack(batches) if batches else np.empty((0, self.embedding_dim), dtype=np.float32)
        if result.size:
            faiss.normalize_L2(result)
        return result


def create_embeddings():
    """Создание быстрых эмбеддингов для чанков."""
    print("🚀 Начинаем создание эмбеддингов...")

    try:
        with open("medical_chunks_final.json", "r", encoding="utf-8") as f:
            chunks_data = json.load(f)
    except FileNotFoundError:
        print("❌ Файл medical_chunks_final.json не найден!")
        print("📝 Сначала запустите обработку PDF (pdf_processor.py)")
        return None

    print(f"📊 Загружено {len(chunks_data)} чанков")
    embedding_model = MedicalEmbeddingModel(vocab_size=50000, embedding_dim=512, hidden_dim=512)
    embedding_model.build_vocab_from_chunks(chunks_data)
    embedding_model.train_model(chunks_data, epochs=1, batch_size=64, learning_rate=0.001)

    texts = [chunk["text"] for chunk in chunks_data]
    embeddings = embedding_model.encode(texts, batch_size=256)

    for i, chunk in enumerate(chunks_data):
        chunk["embedding"] = embeddings[i].astype(float).tolist()

    output_file = "medical_embeddings.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(chunks_data, f, ensure_ascii=False, indent=2)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings.astype("float32"))
    faiss.write_index(index, "medical_faiss_index.faiss")

    metadata = []
    for i, chunk in enumerate(chunks_data):
        metadata.append(
            {
                "chunk_id": chunk["chunk_id"],
                "cancer_type": chunk["cancer_type"],
                "source_file": chunk["metadata"].get("source_file"),
                "chunk_number": chunk["metadata"].get("chunk_number"),
                "text_preview": chunk["text"][:160] + "..." if len(chunk["text"]) > 160 else chunk["text"],
                "source_pages": chunk["metadata"].get("source_pages", []),
            }
        )

    with open("medical_faiss_index_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"✅ Эмбеддинги созданы и сохранены в {output_file}")
    print("✅ FAISS индекс создан: medical_faiss_index.faiss")
    print(f"📊 Размерность эмбеддингов: {embeddings.shape[1]}")
    print(f"📊 Количество эмбеддингов: {len(embeddings)}")
    print("🎉 Быстрая модель готова к использованию!")
    return chunks_data


if __name__ == "__main__":
    create_embeddings()
