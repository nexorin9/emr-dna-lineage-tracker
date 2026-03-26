"""
文本风格向量提取模块
支持多种向量化方法：TF-IDF 和句子嵌入
"""

import json
import pickle
import argparse
import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Union

# 添加当前目录到路径以支持模块导入
_current_dir = os.path.dirname(os.path.abspath(__file__))
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


class BaseVectorizer:
    """向量提取器基类"""

    def fit(self, texts: List[str]) -> "BaseVectorizer":
        """拟合向量化器"""
        raise NotImplementedError

    def transform(self, texts: List[str]) -> np.ndarray:
        """将文本转换为向量"""
        raise NotImplementedError

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """拟合并转换"""
        return self.fit(texts).transform(texts)

    def save(self, path: str) -> None:
        """保存向量化器状态"""
        raise NotImplementedError

    def load(self, path: str) -> None:
        """加载向量化器状态"""
        raise NotImplementedError


class TfidfVectorizerImpl(BaseVectorizer):
    """TF-IDF 向量化实现"""

    def __init__(self, max_features: int = 5000, ngram_range: tuple = (1, 2),
                 min_df: int = 1, max_df: float = 0.95, reduction_dim: Optional[int] = None,
                 analyzer: str = 'char'):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.reduction_dim = reduction_dim
        self.analyzer = analyzer
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._reducer: Optional[TruncatedSVD] = None

    def fit(self, texts: List[str]) -> "TfidfVectorizerImpl":
        self._vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            max_df=self.max_df,
            analyzer=self.analyzer
        )
        self._vectorizer.fit(texts)

        if self.reduction_dim is not None and self.reduction_dim < self.max_features:
            self._reducer = TruncatedSVD(n_components=self.reduction_dim)
            doc_term_matrix = self._vectorizer.transform(texts)
            self._reducer.fit(doc_term_matrix)

        return self

    def transform(self, texts: List[str]) -> np.ndarray:
        if self._vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit() first.")

        vectors = self._vectorizer.transform(texts)

        if self._reducer is not None:
            vectors = self._reducer.transform(vectors)

        # 性能优化：只有当需要时才转换为密集数组
        # 稀疏矩阵可以直接用于后续计算
        if hasattr(vectors, 'toarray'):
            return vectors.toarray()
        return vectors

    def transform_sparse(self, texts: List[str]) -> np.ndarray:
        """转换为稀疏矩阵（内存优化版本）"""
        if self._vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit() first.")

        vectors = self._vectorizer.transform(texts)

        if self._reducer is not None:
            vectors = self._reducer.transform(vectors)

        # 返回稀疏矩阵，不转换为密集数组
        return vectors

    def save(self, path: str) -> None:
        with open(path, 'wb') as f:
            pickle.dump({
                'vectorizer': self._vectorizer,
                'reducer': self._reducer,
                'max_features': self.max_features,
                'ngram_range': self.ngram_range,
                'min_df': self.min_df,
                'max_df': self.max_df,
                'reduction_dim': self.reduction_dim
            }, f)

    def load(self, path: str) -> None:
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self._vectorizer = data['vectorizer']
        self._reducer = data.get('reducer')
        self.max_features = data['max_features']
        self.ngram_range = data['ngram_range']
        self.min_df = data['min_df']
        self.max_df = data['max_df']
        self.reduction_dim = data.get('reduction_dim')


class SentenceEmbeddingVectorizer(BaseVectorizer):
    """基于 sentence-transformers 的句子嵌入向量化"""

    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', batch_size: int = 32):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        self._dim = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
            except ImportError:
                raise ImportError(
                    "sentence-transformers not installed. "
                    "Install with: pip install sentence-transformers"
                )

    def fit(self, texts: List[str]) -> "SentenceEmbeddingVectorizer":
        self._load_model()
        embeddings = self._model.encode(texts, batch_size=self.batch_size, show_progress_bar=False)
        self._dim = embeddings.shape[1]
        return self

    def transform(self, texts: List[str]) -> np.ndarray:
        self._load_model()
        return self._model.encode(texts, batch_size=self.batch_size, show_progress_bar=False)

    def save(self, path: str) -> None:
        # sentence-transformers 模型不保存权重，只保存配置
        with open(path, 'wb') as f:
            pickle.dump({
                'model_name': self.model_name,
                'batch_size': self.batch_size,
                'dim': self._dim
            }, f)

    def load(self, path: str) -> None:
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.model_name = data['model_name']
        self.batch_size = data['batch_size']
        self._dim = data.get('dim')


class VectorizerFactory:
    """向量提取器工厂类"""

    _vectorizers = {
        'tfidf': TfidfVectorizerImpl,
        'tf-idf': TfidfVectorizerImpl,
        'sentence-bert': SentenceEmbeddingVectorizer,
        'sentence-transformers': SentenceEmbeddingVectorizer,
        'sbert': SentenceEmbeddingVectorizer
    }

    @classmethod
    def create(cls, method: str, **kwargs) -> BaseVectorizer:
        """创建向量提取器实例"""
        method_lower = method.lower()
        if method_lower not in cls._vectorizers:
            available = ', '.join(cls._vectorizers.keys())
            raise ValueError(f"Unknown vectorization method: {method}. Available: {available}")

        return cls._vectorizers[method_lower](**kwargs)

    @classmethod
    def register(cls, name: str, vectorizer_class: type) -> None:
        """注册新的向量化方法"""
        cls._vectorizers[name.lower()] = vectorizer_class

    @classmethod
    def available_methods(cls) -> List[str]:
        """返回所有可用的向量化方法"""
        return list(cls._vectorizers.keys())


def load_records(input_path: str) -> List[Dict[str, Any]]:
    """加载病历数据"""
    path = Path(input_path)

    if path.suffix == '.json':
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            elif isinstance(data, dict) and 'records' in data:
                return data['records']
            else:
                return [data]
    elif path.suffix == '.txt':
        with open(path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            return [{'id': f'record_{i}', 'text': line.strip()} for i, line in enumerate(lines) if line.strip()]
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")


def extract_texts(records: List[Dict[str, Any]]) -> List[str]:
    """从病历记录中提取文本"""
    texts = []
    for record in records:
        if isinstance(record, dict):
            if 'text' in record:
                texts.append(record['text'])
            elif 'content' in record:
                texts.append(record['content'])
            elif 'chief_complaint' in record and 'diagnosis' in record:
                texts.append(f"{record.get('chief_complaint', '')} {record.get('diagnosis', '')}")
            else:
                text = ' '.join(str(v) for v in record.values() if isinstance(v, str))
                texts.append(text)
        elif isinstance(record, str):
            texts.append(record)
    return texts


def vectorize_records(
    input_path: str,
    output_path: str,
    method: str = 'tfidf',
    **kwargs
) -> Dict[str, Any]:
    """
    对病历数据进行向量化

    Args:
        input_path: 输入病历文件路径
        output_path: 输出向量文件路径
        method: 向量化方法 (tfidf, sentence-bert)
        **kwargs: 传递给向量化器的额外参数

    Returns:
        包含向量化和元信息的字典
    """
    records = load_records(input_path)
    texts = extract_texts(records)

    vectorizer = VectorizerFactory.create(method, **kwargs)
    vectors = vectorizer.fit_transform(texts)

    result = {
        'method': method,
        'num_records': len(records),
        'vector_dim': vectors.shape[1] if len(vectors.shape) > 1 else 1,
        'record_ids': [r.get('id', f'record_{i}') for i, r in enumerate(records)],
        'vectors': vectors.tolist() if hasattr(vectors, 'tolist') else vectors,
        'params': kwargs
    }

    vectorizer.save(output_path.replace('.pkl', '_model.pkl'))

    with open(output_path, 'wb') as f:
        pickle.dump(result, f)

    return result


def main():
    parser = argparse.ArgumentParser(description='病历文本向量化工具')
    parser.add_argument('--input', required=True, help='输入病历文件路径 (JSON 或 TXT)')
    parser.add_argument('--output', required=True, help='输出向量文件路径 (.pkl)')
    parser.add_argument('--method', default='tfidf',
                        choices=['tfidf', 'sentence-bert'],
                        help='向量化方法')
    parser.add_argument('--max-features', type=int, default=5000,
                        help='TF-IDF 最大特征数')
    parser.add_argument('--reduction-dim', type=int, default=None,
                        help='降维后的维度')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Sentence-BERT 批处理大小')

    args = parser.parse_args()

    kwargs = {
        'max_features': args.max_features,
        'reduction_dim': args.reduction_dim
    } if args.method == 'tfidf' else {
        'batch_size': args.batch_size
    }

    result = vectorize_records(args.input, args.output, args.method, **kwargs)

    print(f"向量化完成:")
    print(f"  - 方法: {result['method']}")
    print(f"  - 记录数: {result['num_records']}")
    print(f"  - 向量维度: {result['vector_dim']}")
    print(f"  - 输出: {args.output}")


if __name__ == '__main__':
    main()
