"""
批量分析处理模块测试
"""

import os
import sys
import json
import pickle
import tempfile
import shutil
from pathlib import Path

import pytest
import numpy as np

# 添加 src/python 到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'python'))

from batch_processor import (
    BatchConfig,
    AnalysisCheckpoint,
    BatchVectorizer,
    ParallelSimilarityCalculator,
    BatchProgressManager,
    BatchAnalysisPipeline
)


class TestBatchConfig:
    """测试批处理配置"""

    def test_default_config(self):
        config = BatchConfig()
        assert config.batch_size == 100
        assert config.parallel is False
        assert config.num_workers == 0
        assert config.use_sparse is True
        assert config.checkpoint_interval == 10

    def test_custom_config(self):
        config = BatchConfig(
            batch_size=50,
            parallel=True,
            num_workers=4,
            use_sparse=False,
            checkpoint_interval=5
        )
        assert config.batch_size == 50
        assert config.parallel is True
        assert config.num_workers == 4
        assert config.use_sparse is False
        assert config.checkpoint_interval == 5


class TestAnalysisCheckpoint:
    """测试分析检查点"""

    def test_checkpoint_creation(self):
        checkpoint = AnalysisCheckpoint(
            total_records=100,
            processed_records=50,
            batch_size=10,
            current_batch=5,
            record_ids=['r1', 'r2', 'r3']
        )
        assert checkpoint.total_records == 100
        assert checkpoint.processed_records == 50
        assert checkpoint.batch_size == 10
        assert checkpoint.current_batch == 5
        assert len(checkpoint.record_ids) == 3
        assert checkpoint.is_complete is False

    def test_checkpoint_serialization(self):
        checkpoint = AnalysisCheckpoint(
            total_records=100,
            processed_records=50,
            batch_size=10,
            current_batch=5,
            record_ids=['r1', 'r2', 'r3']
        )
        checkpoint.timestamp = 1234567890.0

        # 序列化为字典
        data = {
            'total_records': checkpoint.total_records,
            'processed_records': checkpoint.processed_records,
            'batch_size': checkpoint.batch_size,
            'current_batch': checkpoint.current_batch,
            'record_ids': checkpoint.record_ids,
            'timestamp': checkpoint.timestamp,
            'is_complete': checkpoint.is_complete
        }

        # 反序列化
        restored = AnalysisCheckpoint(**data)
        assert restored.total_records == checkpoint.total_records
        assert restored.processed_records == checkpoint.processed_records
        assert restored.record_ids == checkpoint.record_ids


class TestBatchProgressManager:
    """测试进度管理器"""

    def setup_method(self):
        self.temp_dir = tempfile.mkdtemp()
        self.checkpoint_file = os.path.join(self.temp_dir, 'test_checkpoint.json')

    def teardown_method(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_save_and_load_checkpoint(self):
        manager = BatchProgressManager(self.checkpoint_file)

        checkpoint = AnalysisCheckpoint(
            total_records=100,
            processed_records=50,
            batch_size=10,
            current_batch=5,
            record_ids=['r1', 'r2', 'r3']
        )

        manager.save_checkpoint(checkpoint)
        assert os.path.exists(self.checkpoint_file)

        loaded = manager.load_checkpoint()
        assert loaded is not None
        assert loaded.total_records == 100
        assert loaded.processed_records == 50
        assert loaded.record_ids == ['r1', 'r2', 'r3']

    def test_load_nonexistent_checkpoint(self):
        manager = BatchProgressManager(self.checkpoint_file)
        loaded = manager.load_checkpoint()
        assert loaded is None

    def test_clear_checkpoint(self):
        manager = BatchProgressManager(self.checkpoint_file)

        checkpoint = AnalysisCheckpoint(total_records=100)
        manager.save_checkpoint(checkpoint)
        assert os.path.exists(self.checkpoint_file)

        manager.clear_checkpoint()
        assert not os.path.exists(self.checkpoint_file)


class TestBatchVectorizer:
    """测试批量向量化器"""

    def setup_method(self):
        self.temp_dir = tempfile.mkdtemp()

    def teardown_method(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_batch_vectorizer_creation(self):
        config = BatchConfig(batch_size=10)
        vectorizer = BatchVectorizer(config, method='tfidf')
        assert vectorizer.method == 'tfidf'
        assert vectorizer.config.batch_size == 10

    def test_batch_vectorizer_fit(self):
        config = BatchConfig(batch_size=10)
        vectorizer = BatchVectorizer(config, method='tfidf')

        texts = [
            "患者男性，65岁，因咳嗽入院",
            "患者女性，58岁，因腹痛入院",
            "患者男性，72岁，因头晕入院"
        ]

        vectorizer.fit(texts)
        assert vectorizer.vectorizer is not None

    def test_batch_vectorizer_transform_batch(self):
        config = BatchConfig(batch_size=10)
        vectorizer = BatchVectorizer(config, method='tfidf')

        texts = [
            "患者男性，65岁，因咳嗽入院",
            "患者女性，58岁，因腹痛入院",
            "患者男性，72岁，因头晕入院"
        ]

        vectorizer.fit(texts)
        batch_vectors, batch_ids = vectorizer.transform_batch(texts[:2], ['r1', 'r2'])

        assert batch_vectors.shape[0] == 2
        assert len(batch_ids) == 2
        assert batch_ids == ['r1', 'r2']

    def test_incremental_add(self):
        config = BatchConfig(batch_size=10)
        vectorizer = BatchVectorizer(config, method='tfidf')

        initial_texts = [
            "患者男性，65岁，因咳嗽入院",
            "患者女性，58岁，因腹痛入院"
        ]

        vectorizer.fit(initial_texts)

        new_texts = ["患者男性，72岁，因头晕入院"]
        new_ids = ['new_1']

        new_vectors, new_record_ids = vectorizer.incremental_add(new_texts, new_ids)

        assert new_vectors.shape[0] == 1
        assert new_record_ids == ['new_1']


class TestParallelSimilarityCalculator:
    """测试并行相似度计算器"""

    def test_calculator_creation(self):
        config = BatchConfig(parallel=True, num_workers=2)
        calculator = ParallelSimilarityCalculator(config)
        assert calculator.num_workers == 2

    def test_calculator_auto_workers(self):
        config = BatchConfig(parallel=True, num_workers=0)
        calculator = ParallelSimilarityCalculator(config)
        assert calculator.num_workers >= 1

    def test_compute_similarity_matrix_sequential(self):
        """测试顺序相似度计算（数据量小不启用并行）"""
        config = BatchConfig(parallel=False, use_sparse=False)
        calculator = ParallelSimilarityCalculator(config)

        vectors = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.9, 0.1, 0.0]
        ])

        similarity_matrix = calculator.compute_similarity_matrix_parallel(
            vectors, method='cosine', threshold=0.0
        )

        assert similarity_matrix.shape == (4, 4)
        # 对角线应该都是1
        assert np.allclose(np.diag(similarity_matrix), 1.0)
        # 相似向量应该接近1
        assert similarity_matrix[0, 3] > 0.9

    def test_compute_similarity_matrix_with_threshold(self):
        config = BatchConfig(parallel=False, use_sparse=False)
        calculator = ParallelSimilarityCalculator(config)

        vectors = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.5, 0.0]  # 与第一个向量有一定相似度
        ])

        similarity_matrix = calculator.compute_similarity_matrix_parallel(
            vectors, method='cosine', threshold=0.3
        )

        # 低于阈值的应该是0
        assert similarity_matrix[1, 2] < 0.3 or similarity_matrix[1, 2] == 0.0

    def test_compute_incremental_similarity(self):
        """测试增量相似度计算"""
        config = BatchConfig(parallel=False, use_sparse=False)
        calculator = ParallelSimilarityCalculator(config)

        existing_vectors = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ])

        new_vectors = np.array([
            [0.9, 0.1, 0.0],
            [0.0, 0.0, 1.0]
        ])

        similarity_matrix = calculator.compute_incremental_similarity(
            existing_vectors, new_vectors, method='cosine', threshold=0.0
        )

        assert similarity_matrix.shape == (2, 2)
        # existing[0] 与 new[0] 相似度应该很高
        assert similarity_matrix[0, 0] > 0.9


class TestSparseMatrixSupport:
    """测试稀疏矩阵支持"""

    def test_lil_matrix_creation(self):
        from scipy.sparse import lil_matrix

        matrix = lil_matrix((100, 100), dtype=np.float32)
        matrix[0, 1] = 0.5
        matrix[1, 0] = 0.5

        assert matrix[0, 1] == 0.5
        assert matrix[1, 0] == 0.5

    def test_csr_matrix_conversion(self):
        from scipy.sparse import lil_matrix, csr_matrix

        matrix = lil_matrix((100, 100), dtype=np.float32)
        matrix[0, 1] = 0.5
        matrix[1, 0] = 0.5

        csr = matrix.tocsr()
        assert csr[0, 1] == 0.5
        assert csr[1, 0] == 0.5

    def test_sparse_similarity_computation(self):
        """测试稀疏矩阵相似度计算"""
        config = BatchConfig(parallel=False, use_sparse=True)
        calculator = ParallelSimilarityCalculator(config)

        vectors = np.array([
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.9, 0.1, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0]
        ])

        similarity_matrix = calculator.compute_similarity_matrix_parallel(
            vectors, method='cosine', threshold=0.0
        )

        from scipy.sparse import isspmatrix
        # 注意：我们的实现最后会转为 CSR，所以这里测试转换后的行为
        assert similarity_matrix.shape == (4, 4)


class TestMemoryOptimization:
    """测试内存优化"""

    def test_dense_to_sparse(self):
        """测试密集矩阵转稀疏"""
        from scipy.sparse import csr_matrix

        dense = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.0]
        ])

        sparse = csr_matrix(dense)
        assert sparse.nnz == 2  # 只有2个非零元素

    def test_sparse_similarity_memory(self):
        """测试稀疏矩阵节省内存"""
        from scipy.sparse import lil_matrix

        # 创建一个大的稀疏相似度矩阵
        n = 1000
        matrix = lil_matrix((n, n), dtype=np.float32)

        # 只填充部分元素
        for i in range(n):
            for j in range(i + 1, min(i + 10, n)):
                matrix[i, j] = 0.5
                matrix[j, i] = 0.5

        # 转换为 CSR
        csr = matrix.tocsr()

        # 稀疏矩阵的内存占用应该远小于密集矩阵
        dense_memory = n * n * 4  # float32 = 4 bytes
        sparse_memory = csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes

        # 稀疏矩阵应该更节省内存
        assert sparse_memory < dense_memory * 0.5


if __name__ == '__main__':
    pytest.main([__file__, '-v'])