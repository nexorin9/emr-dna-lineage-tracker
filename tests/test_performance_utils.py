"""
性能优化工具模块测试
"""

import os
import sys
import time
import json
import tempfile
import pytest
import numpy as np

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'python'))

from performance_utils import (
    LazyList,
    GeneratorBatchProcessor,
    ChunkedFileReader,
    MemoryEfficientMatrix,
    StreamingSimilarityCalculator,
    PerformanceMonitor,
    PerformanceMetrics,
    VectorizedOperations
)


class TestLazyList:
    """测试惰性列表"""

    def test_lazy_load(self):
        load_count = 0

        def data_source():
            nonlocal load_count
            load_count += 1
            return list(range(100))

        lazy = LazyList(data_source, max_cached=50)

        # 尚未加载
        assert load_count == 0

        # 第一次访问时加载
        assert len(lazy) == 100
        assert load_count == 1

        # 再次访问不再加载
        _ = lazy[0]
        assert load_count == 1

    def test_iterate(self):
        def data_source():
            return list(range(10))

        lazy = LazyList(data_source)
        result = list(lazy)

        assert result == list(range(10))

    def test_release(self):
        load_count = 0

        def data_source():
            nonlocal load_count
            load_count += 1
            return list(range(100))

        lazy = LazyList(data_source)
        _ = len(lazy)
        assert load_count == 1

        lazy.release()
        assert load_count == 1  # 释放不会重新加载


class TestGeneratorBatchProcessor:
    """测试生成器批处理器"""

    def test_batch_process(self):
        processor = GeneratorBatchProcessor(batch_size=3)

        def items():
            for i in range(10):
                yield i

        def process_fn(batch):
            return [x * 2 for x in batch]

        result = list(processor.process(items(), process_fn))

        assert result == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]

    def test_progress_callback(self):
        processor = GeneratorBatchProcessor(batch_size=3)
        progress_calls = []

        def items():
            for i in range(10):
                yield i

        def process_fn(batch):
            return batch

        def callback(current, total):
            progress_calls.append((current, total))

        list(processor.process(items(), process_fn, progress_callback=callback))

        # 至少应该有几次回调
        assert len(progress_calls) > 0


class TestChunkedFileReader:
    """测试分块文件读取器"""

    def test_read_json_chunks(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump({'records': [{'id': i} for i in range(100)]}, f)
            filepath = f.name

        try:
            reader = ChunkedFileReader(filepath, chunk_size=30)
            chunks = list(reader.read_chunks())

            assert len(chunks) == 4  # 100 / 30 = 4 chunks
            assert len(chunks[0]) == 30
            assert len(chunks[3]) == 10
        finally:
            os.unlink(filepath)

    def test_read_json_object(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump({'id': 'test', 'value': 123}, f)
            filepath = f.name

        try:
            reader = ChunkedFileReader(filepath, chunk_size=10)
            chunks = list(reader.read_chunks())

            assert len(chunks) == 1
            assert chunks[0] == [{'id': 'test', 'value': 123}]
        finally:
            os.unlink(filepath)


class TestMemoryEfficientMatrix:
    """测试内存高效矩阵"""

    def test_set_and_get(self):
        matrix = MemoryEfficientMatrix(10, 10, use_sparse=True)

        matrix.set(0, 0, 1.5)
        matrix.set(5, 5, 2.5)

        assert abs(matrix.get(0, 0) - 1.5) < 0.001
        assert abs(matrix.get(5, 5) - 2.5) < 0.001

    def test_to_dense(self):
        matrix = MemoryEfficientMatrix(5, 5, use_sparse=False)
        matrix.set(0, 0, 1.0)
        matrix.set(2, 3, 2.0)

        dense = matrix.to_dense()

        assert dense.shape == (5, 5)
        assert dense[0, 0] == 1.0
        assert dense[2, 3] == 2.0


class TestStreamingSimilarityCalculator:
    """测试流式相似度计算器"""

    def test_compute_chunk_similarities(self):
        vectors = np.array([
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.9, 0.1]
        ], dtype=np.float32)

        calc = StreamingSimilarityCalculator(chunk_size=2)
        similarities = list(calc.compute_chunk_similarities(vectors, threshold=0.5))

        # 检查是否有结果
        for i, j, sim in similarities:
            assert i < j
            assert sim >= 0.5


class TestPerformanceMonitor:
    """测试性能监控器"""

    def test_start_stop(self):
        monitor = PerformanceMonitor()

        metric = monitor.start("test_operation", {"key": "value"})
        time.sleep(0.05)
        monitor.stop(items_processed=100)

        assert metric.operation == "test_operation"
        assert metric.duration is not None
        assert metric.duration >= 0.01
        assert metric.items_processed == 100

    def test_get_summary(self):
        monitor = PerformanceMonitor()

        monitor.start("op1")
        time.sleep(0.01)
        monitor.stop(items_processed=100)

        monitor.start("op2")
        time.sleep(0.01)
        monitor.stop(items_processed=50)

        summary = monitor.get_summary()

        assert summary['total_operations'] == 2
        assert summary['total_items_processed'] == 150
        assert len(summary['operations']) == 2

    def test_save_report(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            monitor = PerformanceMonitor()

            monitor.start("test_op")
            time.sleep(0.01)
            monitor.stop(items_processed=100)

            filepath = os.path.join(tmpdir, "perf_report.json")
            monitor.save_report(filepath)

            assert os.path.exists(filepath)

            with open(filepath, 'r') as f:
                report = json.load(f)
                assert 'summary' in report
                assert report['summary']['total_operations'] == 1


class TestVectorizedOperations:
    """测试向量化操作"""

    def test_batch_cosine_similarity(self):
        vectors = np.random.rand(50, 20).astype(np.float32)

        result = VectorizedOperations.batch_cosine_similarity(vectors, batch_size=20)

        assert result.shape == (50, 50)
        # 对角线应该是1
        assert np.allclose(np.diag(result), 1.0)
        # 应该对称
        assert np.allclose(result, result.T)

    def test_sparse_cosine_similarity(self):
        vectors = np.random.rand(50, 20).astype(np.float32)

        result = VectorizedOperations.sparse_cosine_similarity(vectors, batch_size=20)

        assert result.shape == (50, 50)
        assert np.allclose(np.diag(result), 1.0)


class TestPerformanceMetrics:
    """测试性能指标"""

    def test_to_dict(self):
        metric = PerformanceMetrics(
            operation="test",
            items_processed=100
        )
        metric.end_time = time.time()
        metric.duration = 1.5
        metric.memory_after_mb = 100.0

        d = metric.to_dict()

        assert d['operation'] == "test"
        assert d['duration_sec'] == 1.5
        assert d['items_processed'] == 100
        assert d['throughput'] == pytest.approx(100 / 1.5, rel=0.1)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])