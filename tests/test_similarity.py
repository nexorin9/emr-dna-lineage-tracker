"""
相似度计算模块单元测试
"""

import json
import pickle
import tempfile
import numpy as np
from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'src' / 'python'))

from similarity import (
    CosineSimilarity,
    EuclideanDistance,
    JaccardSimilarity,
    SimilarityFactory,
    load_vectors,
    compute_similarity_matrix,
    find_similar_pairs,
    save_similarity_matrix
)


class TestCosineSimilarity:
    """余弦相似度计算器测试"""

    def test_identical_vectors(self):
        vec = np.array([1.0, 2.0, 3.0])
        similarity = CosineSimilarity()
        assert similarity.compute(vec, vec) == pytest.approx(1.0)

    def test_opposite_vectors(self):
        vec1 = np.array([1.0, 0.0])
        vec2 = np.array([-1.0, 0.0])
        similarity = CosineSimilarity()
        assert similarity.compute(vec1, vec2) == pytest.approx(-1.0)

    def test_perpendicular_vectors(self):
        vec1 = np.array([1.0, 0.0])
        vec2 = np.array([0.0, 1.0])
        similarity = CosineSimilarity()
        assert similarity.compute(vec1, vec2) == pytest.approx(0.0)

    def test_similar_vectors(self):
        vec1 = np.array([1.0, 2.0, 3.0])
        vec2 = np.array([1.1, 2.1, 3.1])
        similarity = CosineSimilarity()
        sim = similarity.compute(vec1, vec2)
        assert sim > 0.99

    def test_zero_vector(self):
        vec1 = np.array([0.0, 0.0, 0.0])
        vec2 = np.array([1.0, 2.0, 3.0])
        similarity = CosineSimilarity()
        assert similarity.compute(vec1, vec2) == 0.0

    def test_compute_matrix(self):
        vectors = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0]
        ])
        similarity = CosineSimilarity()
        matrix = similarity.compute_matrix(vectors)

        assert matrix.shape == (3, 3)
        assert np.allclose(matrix, matrix.T)
        assert np.allclose(np.diag(matrix), 1.0)
        assert matrix[0, 1] == pytest.approx(0.0)
        assert matrix[0, 2] == pytest.approx(1.0 / np.sqrt(2))


class TestEuclideanDistance:
    """欧氏距离计算器测试"""

    def test_identical_vectors(self):
        vec = np.array([1.0, 2.0, 3.0])
        distance = EuclideanDistance(normalize=False)
        assert distance.compute(vec, vec) == 0.0

    def test_different_vectors(self):
        vec1 = np.array([0.0, 0.0])
        vec2 = np.array([3.0, 4.0])
        distance = EuclideanDistance(normalize=False)
        assert distance.compute(vec1, vec2) == 5.0

    def test_normalized_similarity(self):
        vec1 = np.array([0.0, 0.0])
        vec2 = np.array([0.3, 0.4])
        distance = EuclideanDistance(normalize=True)
        sim = distance.compute(vec1, vec2)
        assert 0 < sim < 1
        assert sim > distance.compute(vec1, np.array([0.5, 0.5]))

    def test_compute_matrix(self):
        vectors = np.array([
            [0.0, 0.0],
            [3.0, 4.0],
            [1.0, 0.0]
        ])
        distance = EuclideanDistance(normalize=True)
        matrix = distance.compute_matrix(vectors)

        assert matrix.shape == (3, 3)
        assert np.allclose(matrix, matrix.T)
        assert np.allclose(np.diag(matrix), 1.0)


class TestJaccardSimilarity:
    """Jaccard 相似度计算器测试"""

    def test_identical_texts(self):
        similarity = JaccardSimilarity()
        text = "患者主诉头痛发热"
        assert similarity.compute(text, text) == 1.0

    def test_no_overlap_texts(self):
        similarity = JaccardSimilarity()
        text1 = "头痛发热"
        text2 = "腹痛腹泻"
        assert similarity.compute(text1, text2) == 0.0

    def test_partial_overlap_texts(self):
        similarity = JaccardSimilarity()
        text1 = "头痛 发热 咳嗽"
        text2 = "头痛 发热 咽痛"
        sim = similarity.compute(text1, text2)
        assert 0 < sim < 1

    def test_empty_texts(self):
        similarity = JaccardSimilarity()
        assert similarity.compute("", "") == 1.0

    def test_compute_matrix_texts(self):
        texts = ["头痛发热", "头痛咽痛", "腹痛腹泻"]
        similarity = JaccardSimilarity()
        matrix = similarity.compute_matrix(texts)

        assert matrix.shape == (3, 3)
        assert np.allclose(matrix, matrix.T)
        assert np.allclose(np.diag(matrix), 1.0)

    def test_lowercase_option(self):
        similarity_no_lower = JaccardSimilarity(lowercase=False)
        similarity_lower = JaccardSimilarity(lowercase=True)

        text1 = "ABC"
        text2 = "abc"

        sim_no_lower = similarity_no_lower.compute(text1, text2)
        sim_lower = similarity_lower.compute(text1, text2)

        assert sim_no_lower == 0.0
        assert sim_lower == 1.0


class TestSimilarityFactory:
    """相似度计算器工厂测试"""

    def test_create_cosine(self):
        sim = SimilarityFactory.create('cosine')
        assert isinstance(sim, CosineSimilarity)

    def test_create_cosine_alias(self):
        sim = SimilarityFactory.create('cos')
        assert isinstance(sim, CosineSimilarity)

    def test_create_euclidean(self):
        sim = SimilarityFactory.create('euclidean')
        assert isinstance(sim, EuclideanDistance)

    def test_create_euclidean_aliases(self):
        assert isinstance(SimilarityFactory.create('euclid'), EuclideanDistance)
        assert isinstance(SimilarityFactory.create('euc'), EuclideanDistance)

    def test_create_jaccard(self):
        sim = SimilarityFactory.create('jaccard')
        assert isinstance(sim, JaccardSimilarity)

    def test_create_jaccard_alias(self):
        sim = SimilarityFactory.create('jac')
        assert isinstance(sim, JaccardSimilarity)

    def test_create_unknown_method_raises(self):
        with pytest.raises(ValueError, match="Unknown similarity method"):
            SimilarityFactory.create('unknown')

    def test_available_methods(self):
        methods = SimilarityFactory.available_methods()
        assert 'cosine' in methods
        assert 'euclidean' in methods
        assert 'jaccard' in methods


class TestComputeSimilarityMatrix:
    """相似度矩阵计算测试"""

    def test_with_threshold(self):
        vectors = np.array([
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0]
        ])
        matrix = compute_similarity_matrix(vectors, method='cosine', threshold=0.8)
        assert matrix[0, 1] > 0
        assert matrix[0, 2] == 0.0


class TestFindSimilarPairs:
    """相似对查找测试"""

    def test_no_similar_pairs(self):
        matrix = np.array([
            [1.0, 0.3, 0.2],
            [0.3, 1.0, 0.1],
            [0.2, 0.1, 1.0]
        ])
        record_ids = ['r1', 'r2', 'r3']
        pairs = find_similar_pairs(matrix, record_ids, threshold=0.8)
        assert len(pairs) == 0

    def test_find_similar_pairs(self):
        matrix = np.array([
            [1.0, 0.95, 0.3],
            [0.95, 1.0, 0.4],
            [0.3, 0.4, 1.0]
        ])
        record_ids = ['r1', 'r2', 'r3']
        pairs = find_similar_pairs(matrix, record_ids, threshold=0.8)

        assert len(pairs) == 1
        assert pairs[0]['record1'] == 'r1'
        assert pairs[0]['record2'] == 'r2'
        assert pairs[0]['similarity'] == 0.95

    def test_pairs_sorted_by_similarity(self):
        matrix = np.array([
            [1.0, 0.5, 0.9],
            [0.5, 1.0, 0.7],
            [0.9, 0.7, 1.0]
        ])
        record_ids = ['r1', 'r2', 'r3']
        pairs = find_similar_pairs(matrix, record_ids, threshold=0.5)

        assert len(pairs) == 3
        assert pairs[0]['similarity'] >= pairs[1]['similarity'] >= pairs[2]['similarity']


class TestSaveAndLoadSimilarityMatrix:
    """相似度矩阵保存和加载测试"""

    def test_save_similarity_matrix(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            matrix = np.array([[1.0, 0.5], [0.5, 1.0]])
            record_ids = ['r1', 'r2']
            output_path = Path(tmpdir) / 'similarity.pkl'

            result = save_similarity_matrix(
                matrix,
                record_ids,
                str(output_path),
                method='cosine',
                metadata={'test': 'data'}
            )

            assert Path(output_path).exists()

            with open(output_path, 'rb') as f:
                loaded = pickle.load(f)

            assert loaded['method'] == 'cosine'
            assert loaded['num_records'] == 2
            assert loaded['record_ids'] == ['r1', 'r2']
            assert np.allclose(np.array(loaded['matrix']), matrix)


class TestLoadVectors:
    """向量加载测试"""

    def test_load_vectors(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data = {
                'vectors': [[1.0, 2.0], [3.0, 4.0]],
                'record_ids': ['r1', 'r2'],
                'method': 'tfidf',
                'num_records': 2,
                'vector_dim': 2
            }
            input_path = Path(tmpdir) / 'vectors.pkl'

            with open(input_path, 'wb') as f:
                pickle.dump(data, f)

            vectors, record_ids, metadata = load_vectors(str(input_path))

            assert vectors.shape == (2, 2)
            assert record_ids == ['r1', 'r2']
            assert metadata['method'] == 'tfidf'


if __name__ == '__main__':
    pytest.main([__file__, '-v'])