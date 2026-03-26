"""
病历文本风格相似度计算模块
支持多种相似度度量：余弦相似度、欧氏距离、Jaccard相似度
"""

import json
import pickle
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np


class BaseSimilarity:
    """相似度计算器基类"""

    def compute(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算两个向量的相似度"""
        raise NotImplementedError

    def compute_matrix(self, vectors: np.ndarray) -> np.ndarray:
        """计算相似度矩阵"""
        raise NotImplementedError


class CosineSimilarity(BaseSimilarity):
    """余弦相似度计算器"""

    def compute(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算两个向量的余弦相似度

        Args:
            vec1: 向量1
            vec2: 向量2

        Returns:
            余弦相似度值，范围 [-1, 1]
        """
        vec1 = np.asarray(vec1).flatten()
        vec2 = np.asarray(vec2).flatten()

        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(np.dot(vec1, vec2) / (norm1 * norm2))

    def compute_matrix(self, vectors: np.ndarray) -> np.ndarray:
        """计算余弦相似度矩阵

        Args:
            vectors: 向量矩阵，shape (n_samples, n_features)

        Returns:
            相似度矩阵，shape (n_samples, n_samples)
        """
        vectors = np.asarray(vectors)

        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        n = vectors.shape[0]
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized = vectors / norms

        similarity_matrix = np.dot(normalized, normalized.T)

        similarity_matrix = np.clip(similarity_matrix, -1.0, 1.0)

        np.fill_diagonal(similarity_matrix, 1.0)

        return similarity_matrix


class EuclideanDistance(BaseSimilarity):
    """欧氏距离计算器（可转换为相似度）"""

    def __init__(self, normalize: bool = True):
        """
        Args:
            normalize: 是否将距离归一化为相似度 (0, 1]，True=距离越小越相似
        """
        self.normalize = normalize

    def compute(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算两个向量的欧氏距离

        Args:
            vec1: 向量1
            vec2: 向量2

        Returns:
            欧氏距离或归一化相似度
        """
        vec1 = np.asarray(vec1).flatten()
        vec2 = np.asarray(vec2).flatten()

        distance = float(np.linalg.norm(vec1 - vec2))

        if self.normalize:
            max_distance = np.sqrt(len(vec1) * 2)
            similarity = 1.0 / (1.0 + min(distance, max_distance))
            return similarity

        return distance

    def compute_matrix(self, vectors: np.ndarray) -> np.ndarray:
        """计算欧氏距离矩阵（向量化版本，性能优化）

        Args:
            vectors: 向量矩阵，shape (n_samples, n_features)

        Returns:
            距离矩阵或归一化相似度矩阵
        """
        vectors = np.asarray(vectors)

        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        n = vectors.shape[0]

        # 性能优化：使用向量化计算欧氏距离矩阵
        # dist(i,j) = ||vi - vj|| = sqrt(||vi||^2 + ||vj||^2 - 2*vi·vj)
        norms_sq = np.sum(vectors ** 2, axis=1)

        # 计算距离矩阵（向量化）
        # distance_matrix[i,j] = sqrt(norms_sq[i] + norms_sq[j] - 2 * dot(vectors[i], vectors[j]))
        # 使用 clip 确保sqrt的输入非负，处理数值精度问题
        inner_term = np.clip(
            norms_sq[:, np.newaxis] + norms_sq[np.newaxis, :] - 2 * np.dot(vectors, vectors.T),
            0.0, None
        )
        distance_matrix = np.sqrt(inner_term)

        if self.normalize:
            max_distance = np.sqrt(vectors.shape[1] * 2)
            similarity_matrix = 1.0 / (1.0 + np.clip(distance_matrix, 0, max_distance))
            np.fill_diagonal(similarity_matrix, 1.0)
            return similarity_matrix

        np.fill_diagonal(distance_matrix, 0.0)
        return distance_matrix


class JaccardSimilarity(BaseSimilarity):
    """Jaccard 相似度计算器（基于词集合）"""

    def __init__(self, tokenize: bool = True, lowercase: bool = True):
        """
        Args:
            tokenize: 是否进行分词
            lowercase: 是否转为小写
        """
        self.tokenize = tokenize
        self.lowercase = lowercase

    def _tokenize(self, text: str) -> set:
        """将文本转换为词集合"""
        if self.lowercase:
            text = text.lower()

        if self.tokenize:
            import re
            tokens = re.findall(r'\w+', text)
            return set(tokens)

        return set(text)

    def compute(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算两个向量的 Jaccard 相似度

        注意：此方法假设输入是文本字符串，而非向量
        如果需要处理向量，请使用 compute_matrix

        Args:
            vec1: 文本字符串或向量
            vec2: 文本字符串或向量

        Returns:
            Jaccard 相似度值，范围 [0, 1]
        """
        if isinstance(vec1, str):
            set1 = self._tokenize(vec1)
        else:
            set1 = set(vec1.flatten())

        if isinstance(vec2, str):
            set2 = self._tokenize(vec2)
        else:
            set2 = set(vec2.flatten())

        if len(set1) == 0 and len(set2) == 0:
            return 1.0

        intersection = len(set1 & set2)
        union = len(set1 | set2)

        if union == 0:
            return 0.0

        return intersection / union

    def compute_matrix(self, vectors: np.ndarray) -> np.ndarray:
        """计算 Jaccard 相似度矩阵

        Args:
            vectors: 文本列表或向量矩阵

        Returns:
            相似度矩阵
        """
        if isinstance(vectors, list) and all(isinstance(v, str) for v in vectors):
            texts = vectors
            n = len(texts)
            sets = [self._tokenize(t) for t in texts]

            matrix = np.zeros((n, n))
            for i in range(n):
                for j in range(i, n):
                    if len(sets[i]) == 0 and len(sets[j]) == 0:
                        sim = 1.0
                    else:
                        intersection = len(sets[i] & sets[j])
                        union = len(sets[i] | sets[j])
                        sim = intersection / union if union > 0 else 0.0
                    matrix[i, j] = sim
                    matrix[j, i] = sim

            np.fill_diagonal(matrix, 1.0)
            return matrix

        n = vectors.shape[0]
        matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(i, n):
                set1 = set(vectors[i].flatten())
                set2 = set(vectors[j].flatten())

                if len(set1) == 0 and len(set2) == 0:
                    sim = 1.0
                else:
                    intersection = len(set1 & set2)
                    union = len(set1 | set2)
                    sim = intersection / union if union > 0 else 0.0

                matrix[i, j] = sim
                matrix[j, i] = sim

        np.fill_diagonal(matrix, 1.0)
        return matrix


class SimilarityFactory:
    """相似度计算器工厂类"""

    _similarities = {
        'cosine': CosineSimilarity,
        'cos': CosineSimilarity,
        'euclidean': EuclideanDistance,
        'euclid': EuclideanDistance,
        'euc': EuclideanDistance,
        'jaccard': JaccardSimilarity,
        'jac': JaccardSimilarity
    }

    @classmethod
    def create(cls, method: str, **kwargs) -> BaseSimilarity:
        """创建相似度计算器实例"""
        method_lower = method.lower()
        if method_lower not in cls._similarities:
            available = ', '.join(cls._similarities.keys())
            raise ValueError(f"Unknown similarity method: {method}. Available: {available}")

        return cls._similarities[method_lower](**kwargs)

    @classmethod
    def register(cls, name: str, similarity_class: type) -> None:
        """注册新的相似度计算方法"""
        cls._similarities[name.lower()] = similarity_class

    @classmethod
    def available_methods(cls) -> List[str]:
        """返回所有可用的相似度计算方法"""
        return list(cls._similarities.keys())


def load_vectors(input_path: str) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
    """加载向量数据

    Args:
        input_path: 向量文件路径 (.pkl)

    Returns:
        (vectors, record_ids, metadata) 元组
    """
    with open(input_path, 'rb') as f:
        data = pickle.load(f)

    vectors = np.array(data['vectors'])
    record_ids = data.get('record_ids', [f'record_{i}' for i in range(len(vectors))])
    metadata = {
        'method': data.get('method', 'unknown'),
        'num_records': data.get('num_records', len(vectors)),
        'vector_dim': data.get('vector_dim', vectors.shape[1] if vectors.ndim > 1 else 1)
    }

    return vectors, record_ids, metadata


def compute_similarity_matrix(
    vectors: np.ndarray,
    method: str = 'cosine',
    threshold: float = 0.0
) -> np.ndarray:
    """计算相似度矩阵

    Args:
        vectors: 向量矩阵
        method: 相似度计算方法
        threshold: 相似度阈值，低于此值设为0

    Returns:
        相似度矩阵
    """
    similarity = SimilarityFactory.create(method)
    matrix = similarity.compute_matrix(vectors)

    if threshold > 0:
        matrix[matrix < threshold] = 0

    return matrix


def find_similar_pairs(
    similarity_matrix: np.ndarray,
    record_ids: List[str],
    threshold: float = 0.8
) -> List[Dict[str, Any]]:
    """从相似度矩阵中找出高于阈值的相似对

    Args:
        similarity_matrix: 相似度矩阵
        record_ids: 记录ID列表
        threshold: 相似度阈值

    Returns:
        相似对列表
    """
    pairs = []
    n = similarity_matrix.shape[0]

    for i in range(n):
        for j in range(i + 1, n):
            sim = similarity_matrix[i, j]
            if sim >= threshold:
                pairs.append({
                    'record1': record_ids[i],
                    'record2': record_ids[j],
                    'similarity': float(sim)
                })

    pairs.sort(key=lambda x: x['similarity'], reverse=True)
    return pairs


def save_similarity_matrix(
    similarity_matrix: np.ndarray,
    record_ids: List[str],
    output_path: str,
    method: str = 'cosine',
    metadata: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """保存相似度矩阵

    Args:
        similarity_matrix: 相似度矩阵
        record_ids: 记录ID列表
        output_path: 输出文件路径
        method: 相似度计算方法
        metadata: 额外的元数据

    Returns:
        保存结果信息
    """
    result = {
        'method': method,
        'num_records': len(record_ids),
        'record_ids': record_ids,
        'matrix': similarity_matrix.tolist(),
        'metadata': metadata or {}
    }

    with open(output_path, 'wb') as f:
        pickle.dump(result, f)

    return result


def similarity_main():
    """CLI 主函数"""
    parser = argparse.ArgumentParser(description='病历文本相似度计算工具')
    parser.add_argument('--vectors', required=True, help='输入向量文件路径 (.pkl)')
    parser.add_argument('--output', required=True, help='输出相似度矩阵文件路径 (.pkl)')
    parser.add_argument('--method', default='cosine',
                        choices=['cosine', 'euclidean', 'jaccard'],
                        help='相似度计算方法')
    parser.add_argument('--threshold', type=float, default=0.0,
                        help='相似度阈值，低于此值设为0')

    args = parser.parse_args()

    vectors, record_ids, vec_metadata = load_vectors(args.vectors)

    print(f"加载向量数据:")
    print(f"  - 记录数: {vec_metadata['num_records']}")
    print(f"  - 向量维度: {vec_metadata['vector_dim']}")
    print(f"  - 向量化方法: {vec_metadata['method']}")

    similarity_matrix = compute_similarity_matrix(
        vectors,
        method=args.method,
        threshold=args.threshold
    )

    result = save_similarity_matrix(
        similarity_matrix,
        record_ids,
        args.output,
        method=args.method,
        metadata=vec_metadata
    )

    similar_pairs = find_similar_pairs(similarity_matrix, record_ids, threshold=0.8)

    print(f"\n相似度计算完成:")
    print(f"  - 方法: {args.method}")
    print(f"  - 矩阵形状: {similarity_matrix.shape}")
    print(f"  - 输出: {args.output}")

    if similar_pairs:
        print(f"\n高度相似的病历对 (相似度 >= 0.8):")
        for pair in similar_pairs[:10]:
            print(f"  - {pair['record1']} <-> {pair['record2']}: {pair['similarity']:.4f}")
        if len(similar_pairs) > 10:
            print(f"  ... 还有 {len(similar_pairs) - 10} 对")


if __name__ == '__main__':
    similarity_main()