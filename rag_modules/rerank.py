"""
重排序模块
"""

from collections import Counter, OrderedDict
from math import fsum, log1p
import re
from threading import Lock
from typing import List, Optional, Sequence
from unicodedata import normalize

import numpy as np

from langchain_core.documents import Document


class EmbeddingReranker:
    """基于嵌入相似度的重排器，对混合检索候选集做二次精排。

    混合检索里的 RRF 融合只做「排名合并」：它只看每个文档在两路检索里
    排第几，不重新读文档内容和 query 的语义匹配度。本重排器用嵌入模型
    结合余弦相似度和查询字面片段覆盖率精排，让包含专业术语的证据块
    在语义相近但术语不同的候选中得到适当加分。

    设计说明：
    - 复用索引构建时的嵌入模型。
    - 进程内缓存重复命中的文档向量，新文本仍由当前模型编码。
    - 只在「召回阶段之后」对候选集精排（宽进严出），不改变召回逻辑。
    """

    _LEXICAL_WEIGHT = 0.20
    _MAX_CACHED_VECTORS = 512
    _WORD_SPANS = re.compile(r"[^\W\d_]+|[a-z0-9_]+")

    def __init__(self, embeddings, corpus: Sequence[Document] = ()):
        self.embeddings = embeddings
        self._corpus_size = len(corpus)
        self._term_document_counts = Counter(
            term for doc in corpus for term in self._trigrams(doc.page_content)
        )
        self._cache_capacity = min(len(corpus) or self._MAX_CACHED_VECTORS, self._MAX_CACHED_VECTORS)
        self._document_vectors: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_lock = Lock()

    @classmethod
    def _trigrams(cls, text: str) -> set[str]:
        """提取词内三字符片段，兼顾中文术语和英文标识符。"""
        spans = cls._WORD_SPANS.findall(normalize("NFKC", text).casefold())
        return {span[i:i + 3] for span in spans for i in range(len(span) - 2)}

    @staticmethod
    def _cosine(a, b) -> float:
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)

    def _embed_candidates(self, documents: List[Document]) -> list[list[float]]:
        texts = [doc.page_content for doc in documents]
        unique_texts = dict.fromkeys(texts)
        with self._cache_lock:
            vectors = {
                text: self._document_vectors[text]
                for text in unique_texts
                if text in self._document_vectors
            }
            missing = [text for text in unique_texts if text not in vectors]
            if missing:
                vectors.update(zip(missing, self.embeddings.embed_documents(missing), strict=True))
            for text in unique_texts:
                self._document_vectors[text] = vectors[text]
                self._document_vectors.move_to_end(text)
            while len(self._document_vectors) > self._cache_capacity:
                self._document_vectors.popitem(last=False)
        return [vectors[text] for text in texts]

    def rerank(self, query: str, documents: List[Document], top_n: Optional[int] = None) -> List[Document]:
        """
        对候选文档按语义相似度与字面覆盖率重排。

        Args:
            query: 查询文本
            documents: 待重排的候选文档列表
            top_n: 返回前 N 条，None 表示返回全部（按相似度降序）

        Returns:
            重排后的文档列表
        """
        if not documents:
            return documents

        q_vec = self.embeddings.embed_query(query)
        doc_vecs = self._embed_candidates(documents)

        query_weights = {
            term: log1p(self._corpus_size / (1 + self._term_document_counts[term]))
            for term in self._trigrams(query)
        }
        total_weight = fsum(query_weights.values()) or 1.0
        scored = []
        for doc, vector in zip(documents, doc_vecs):
            matched_terms = self._trigrams(doc.page_content) & query_weights.keys()
            lexical_coverage = fsum(query_weights[term] for term in matched_terms) / total_weight
            score = self._cosine(q_vec, vector) + self._LEXICAL_WEIGHT * lexical_coverage
            scored.append((score, doc))
        scored.sort(key=lambda x: x[0], reverse=True)

        if top_n:
            return [d for _, d in scored[:top_n]]
        return [d for _, d in scored]
