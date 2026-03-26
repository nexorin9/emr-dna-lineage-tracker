"""
性能基准测试模块测试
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

from benchmark import (
    BenchmarkResult,
    BenchmarkReport,
    MemoryTracker,
    BenchmarkRunner,
    generate_test_data
)


class TestBenchmarkResult:
    """测试 BenchmarkResult 数据类"""

    def test_to_dict(self):
        result = BenchmarkResult(
            operation="test_op",
            dataset_size=100,
            elapsed_time=1.234,
            memory_peak_mb=50.5,
            memory_delta_mb=10.2,
            items_per_second=81.1,
            metadata={"key": "value"}
        )

        d = result.to_dict()
        assert d['operation'] == "test_op"
        assert d['dataset_size'] == 100
        assert d['elapsed_time_sec'] == 1.234
        assert d['memory_peak_mb'] == 50.5
        assert d['memory_delta_mb'] == 10.2
        assert d['items_per_second'] == 81.1
        assert d['metadata'] == {"key": "value"}


class TestBenchmarkReport:
    """测试 BenchmarkReport 数据类"""

    def test_to_dict(self):
        report = BenchmarkReport(
            timestamp=1234567890.0,
            python_version="3.9.0",
            platform="Linux",
            results=[],
            system_info={"cpu_count": 4}
        )

        d = report.to_dict()
        assert d['timestamp'] == 1234567890.0
        assert d['python_version'] == "3.9.0"
        assert d['platform'] == "Linux"
        assert d['results'] == []
        assert d['system_info'] == {"cpu_count": 4}


class TestMemoryTracker:
    """测试内存追踪器"""

    def test_start_stop(self):
        tracker = MemoryTracker()
        tracker.start()
        time.sleep(0.01)  # 短暂延迟确保内存使用有变化

        peak, delta = tracker.stop()
        assert peak >= 0
        assert delta >= 0

    def test_get_current_memory(self):
        tracker = MemoryTracker()
        mem = tracker.get_current_memory()
        assert mem >= 0


class TestBenchmarkRunner:
    """测试基准测试运行器"""

    def test_run(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(output_dir=tmpdir)

            def dummy_operation(size):
                time.sleep(0.01)
                return list(range(size))

            result = runner.run("test_op", 100, dummy_operation, 100)

            assert result.operation == "test_op"
            assert result.dataset_size == 100
            assert result.elapsed_time >= 0.01
            assert result.items_per_second >= 0

    def test_compare_vectorizers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(output_dir=tmpdir)
            texts = generate_test_data(20, text_length=200)

            results = runner.compare_vectorizers(texts, max_features_list=[500, 1000])

            assert len(results) == 2
            assert results[0].operation == "TF-IDF (max_features=500)"
            assert results[1].operation == "TF-IDF (max_features=1000)"

    def test_compare_similarity_methods(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(output_dir=tmpdir)
            vectors = np.random.rand(30, 50).astype(np.float32)

            results = runner.compare_similarity_methods(vectors, methods=['cosine', 'euclidean'])

            assert len(results) == 2

    def test_benchmark_tree_builders(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(output_dir=tmpdir)
            n = 20
            similarity_matrix = np.random.rand(n, n).astype(np.float32)
            np.fill_diagonal(similarity_matrix, 1.0)
            record_ids = [f"record_{i}" for i in range(n)]

            results = runner.benchmark_tree_builders(
                similarity_matrix, record_ids, methods=['greedy', 'mst']
            )

            assert len(results) == 2

    def test_generate_report(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(output_dir=tmpdir)

            # 添加一些模拟结果
            runner.results.append(BenchmarkResult(
                operation="test",
                dataset_size=100,
                elapsed_time=1.0,
                memory_peak_mb=50.0,
                memory_delta_mb=10.0,
                items_per_second=100.0
            ))

            report = runner.generate_report()
            assert report.timestamp > 0
            assert len(report.results) == 1

    def test_save_report(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(output_dir=tmpdir)

            runner.results.append(BenchmarkResult(
                operation="test",
                dataset_size=100,
                elapsed_time=1.0,
                memory_peak_mb=50.0,
                memory_delta_mb=10.0,
                items_per_second=100.0
            ))

            report = runner.generate_report()
            filepath = runner.save_report(report, "test_report.json")

            assert os.path.exists(filepath)

            with open(filepath, 'r') as f:
                saved = json.load(f)
                assert saved['results'][0]['operation'] == "test"


class TestGenerateTestData:
    """测试测试数据生成"""

    def test_generate_test_data(self):
        texts = generate_test_data(10, text_length=100)

        assert len(texts) == 10
        for text in texts:
            assert len(text) <= 100

    def test_generate_test_data_large(self):
        texts = generate_test_data(100, text_length=500)

        assert len(texts) == 100
        for text in texts:
            assert len(text) <= 500


class TestIntegration:
    """集成测试"""

    def test_full_benchmark_pipeline(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(output_dir=tmpdir)
            texts = generate_test_data(50, text_length=200)

            # 测试向量化
            vec_results = runner.compare_vectorizers(texts, max_features_list=[500])

            # 测试相似度
            from vectorizer import TfidfVectorizerImpl
            vec = TfidfVectorizerImpl(max_features=500)
            vectors = vec.fit_transform(texts)

            sim_results = runner.compare_similarity_methods(vectors, methods=['cosine'])

            # 测试树构建
            from similarity import CosineSimilarity
            sim = CosineSimilarity()
            matrix = sim.compute_matrix(vectors)

            tree_results = runner.benchmark_tree_builders(
                matrix, [f"r{i}" for i in range(len(texts))], methods=['greedy']
            )

            # 生成报告
            report = runner.generate_report()

            assert len(report.results) >= 3
            assert report.python_version is not None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])