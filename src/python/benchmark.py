"""
性能基准测试模块
用于测试向量化、相似度计算和家族树构建的性能
"""

import time
import json
import pickle
import argparse
import tracemalloc
import gc
import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, field
from functools import wraps
import numpy as np

# 添加 src/python 目录到路径以支持模块导入
_current_dir = os.path.dirname(os.path.abspath(__file__))
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)

# 性能指标数据类
@dataclass
class BenchmarkResult:
    """基准测试结果"""
    operation: str
    dataset_size: int
    elapsed_time: float  # 秒
    memory_peak_mb: float
    memory_delta_mb: float
    items_per_second: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'operation': self.operation,
            'dataset_size': self.dataset_size,
            'elapsed_time_sec': round(self.elapsed_time, 4),
            'memory_peak_mb': round(self.memory_peak_mb, 2),
            'memory_delta_mb': round(self.memory_delta_mb, 2),
            'items_per_second': round(self.items_per_second, 2),
            'metadata': self.metadata
        }


@dataclass
class BenchmarkReport:
    """基准测试报告"""
    timestamp: float
    python_version: str
    platform: str
    results: List[BenchmarkResult] = field(default_factory=list)
    system_info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'timestamp': self.timestamp,
            'python_version': self.python_version,
            'platform': self.platform,
            'system_info': self.system_info,
            'results': [r.to_dict() for r in self.results]
        }


def get_memory_usage() -> float:
    """获取当前内存使用量（MB）"""
    import psutil
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


class MemoryTracker:
    """内存追踪器"""

    def __init__(self):
        self.start_memory: float = 0
        self.peak_memory: float = 0
        self.tracemalloc_started: bool = False

    def start(self) -> None:
        """开始追踪内存"""
        gc.collect()
        self.start_memory = get_memory_usage()
        tracemalloc.start()
        self.tracemalloc_started = True

    def stop(self) -> tuple[float, float]:
        """停止追踪内存，返回 (峰值内存MB, 内存增量MB)"""
        if self.tracemalloc_started:
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            self.tracemalloc_started = False

            peak_mb = peak / 1024 / 1024
            delta_mb = (current - self.start_memory * 1024 * 1024) / 1024 / 1024
            return peak_mb, max(0, delta_mb)
        return 0.0, 0.0

    def get_current_memory(self) -> float:
        """获取当前内存使用量（MB）"""
        return get_memory_usage()


class BenchmarkRunner:
    """基准测试运行器"""

    def __init__(self, output_dir: str = ".benchmarks"):
        self.output_dir = output_dir
        self.results: List[BenchmarkResult] = []
        os.makedirs(output_dir, exist_ok=True)

    def run(
        self,
        operation: str,
        dataset_size: int,
        func: Callable,
        *args,
        **kwargs
    ) -> BenchmarkResult:
        """运行单个基准测试"""
        # 启动内存追踪
        tracker = MemoryTracker()
        tracker.start()

        # 运行函数并计时
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start_time

        # 停止内存追踪
        peak_mb, delta_mb = tracker.stop()

        # 计算吞吐量
        items_per_sec = dataset_size / elapsed if elapsed > 0 else 0

        benchmark_result = BenchmarkResult(
            operation=operation,
            dataset_size=dataset_size,
            elapsed_time=elapsed,
            memory_peak_mb=peak_mb,
            memory_delta_mb=delta_mb,
            items_per_second=items_per_sec
        )

        self.results.append(benchmark_result)
        return benchmark_result

    def compare_vectorizers(
        self,
        texts: List[str],
        max_features_list: List[int] = None
    ) -> List[BenchmarkResult]:
        """比较不同向量化器的性能"""
        if max_features_list is None:
            max_features_list = [1000, 3000, 5000]

        results = []

        for max_features in max_features_list:
            from vectorizer import TfidfVectorizerImpl

            # 测试 TF-IDF 向量化
            def vectorize_tfidf():
                vec = TfidfVectorizerImpl(max_features=max_features)
                vec.fit(texts)
                return vec.transform(texts)

            result = self.run(
                f"TF-IDF (max_features={max_features})",
                len(texts),
                vectorize_tfidf
            )
            results.append(result)
            print(f"  TF-IDF (max_features={max_features}): {result.elapsed_time:.4f}s, "
                  f"内存峰值: {result.memory_peak_mb:.2f}MB")

        return results

    def compare_similarity_methods(
        self,
        vectors: np.ndarray,
        methods: List[str] = None
    ) -> List[BenchmarkResult]:
        """比较不同相似度计算方法的性能"""
        if methods is None:
            methods = ['cosine', 'euclidean']

        results = []

        for method in methods:
            from similarity import SimilarityFactory

            def compute_similarity():
                similarity = SimilarityFactory.create(method)
                return similarity.compute_matrix(vectors)

            result = self.run(
                f"Similarity ({method})",
                vectors.shape[0],
                compute_similarity
            )
            results.append(result)
            print(f"  {method}: {result.elapsed_time:.4f}s, "
                  f"内存峰值: {result.memory_peak_mb:.2f}MB")

        return results

    def benchmark_tree_builders(
        self,
        similarity_matrix: np.ndarray,
        record_ids: List[str],
        methods: List[str] = None
    ) -> List[BenchmarkResult]:
        """比较不同树构建算法的性能"""
        if methods is None:
            methods = ['greedy', 'hierarchical', 'mst']

        results = []

        for method in methods:
            from family_tree import TreeBuilderFactory

            def build_tree():
                builder = TreeBuilderFactory.create(method, threshold=0.8)
                return builder.build(similarity_matrix, record_ids)

            result = self.run(
                f"TreeBuilder ({method})",
                len(record_ids),
                build_tree
            )
            results.append(result)
            print(f"  {method}: {result.elapsed_time:.4f}s, "
                  f"内存峰值: {result.memory_peak_mb:.2f}MB")

        return results

    def benchmark_scaling(
        self,
        texts: List[str],
        sizes: List[int] = None
    ) -> List[BenchmarkResult]:
        """测试不同数据规模的性能"""
        if sizes is None:
            sizes = [10, 50, 100, 500, 1000]

        results = []

        for size in sizes:
            if size > len(texts):
                size = len(texts)

            subset = texts[:size]

            def pipeline():
                from vectorizer import TfidfVectorizerImpl
                from similarity import CosineSimilarity

                vec = TfidfVectorizerImpl(max_features=min(1000, size * 2))
                vectors = vec.fit_transform(subset)

                similarity = CosineSimilarity()
                matrix = similarity.compute_matrix(vectors)

                return vectors, matrix

            result = self.run(
                f"Full Pipeline (n={size})",
                size,
                pipeline
            )
            results.append(result)
            print(f"  规模 {size}: {result.elapsed_time:.4f}s, "
                  f"内存峰值: {result.memory_peak_mb:.2f}MB")

        return results

    def benchmark_memory_efficiency(
        self,
        texts: List[str],
        batch_sizes: List[int] = None
    ) -> List[BenchmarkResult]:
        """测试不同批处理大小的内存效率"""
        if batch_sizes is None:
            batch_sizes = [10, 50, 100, 200]

        results = []

        for batch_size in batch_sizes:
            from batch_processor import BatchVectorizer, BatchConfig, ParallelSimilarityCalculator

            def batch_processing():
                config = BatchConfig(batch_size=batch_size, use_sparse=True)
                vectorizer = BatchVectorizer(config, method='tfidf', max_features=1000)
                vectors = vectorizer.fit(texts).transform_batch(texts, [f"r{i}" for i in range(len(texts))])[0]

                calc = ParallelSimilarityCalculator(config)
                matrix = calc.compute_similarity_matrix_parallel(vectors, method='cosine')
                return matrix

            result = self.run(
                f"Batch Processing (batch_size={batch_size})",
                len(texts),
                batch_processing
            )
            results.append(result)
            print(f"  批大小 {batch_size}: {result.elapsed_time:.4f}s, "
                  f"内存峰值: {result.memory_peak_mb:.2f}MB")

        return results

    def generate_report(self) -> BenchmarkReport:
        """生成基准测试报告"""
        import platform

        report = BenchmarkReport(
            timestamp=time.time(),
            python_version=sys.version,
            platform=platform.platform(),
            results=self.results,
            system_info={
                'cpu_count': os.cpu_count(),
                'memory_total_gb': None  # 可通过 psutil 获取
            }
        )

        return report

    def save_report(self, report: BenchmarkReport, filename: str = None) -> str:
        """保存报告到文件"""
        if filename is None:
            filename = f"benchmark_{int(time.time())}.json"

        filepath = os.path.join(self.output_dir, filename)

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report.to_dict(), f, indent=2, ensure_ascii=False)

        return filepath

    def print_summary(self, report: BenchmarkReport) -> None:
        """打印测试摘要"""
        print("\n" + "=" * 60)
        print("性能基准测试摘要")
        print("=" * 60)
        print(f"Python 版本: {report.python_version}")
        print(f"平台: {report.platform}")
        print(f"CPU 核心数: {report.system_info.get('cpu_count', 'N/A')}")
        print(f"测试时间: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(report.timestamp))}")
        print()

        # 按操作类型分组打印
        operations = {}
        for result in report.results:
            if result.operation not in operations:
                operations[result.operation] = []
            operations[result.operation].append(result)

        for op_name, op_results in operations.items():
            print(f"\n{op_name}:")
            for r in op_results:
                print(f"  数据规模: {r.dataset_size} 条")
                print(f"  耗时: {r.elapsed_time:.4f}s")
                print(f"  内存峰值: {r.memory_peak_mb:.2f}MB")
                print(f"  吞吐量: {r.items_per_second:.2f} items/s")


def generate_test_data(n_records: int, text_length: int = 500) -> List[str]:
    """生成模拟病历文本数据"""
    import random

    medical_terms = [
        "患者", "检查", "诊断", "治疗", "血压", "血糖", "体温", "脉搏",
        "呼吸", "心率", "血常规", "尿常规", "肝功能", "肾功能", "血脂",
        "心电图", "超声", "CT", "MRI", "X光", "处方", "药物", "手术",
        "入院", "出院", "病历", "医嘱", "护理", "体温单", "化验单"
    ]

    actions = [
        "进行", "完成", "发现", "显示", "提示", "符合", "建议", "观察",
        "记录", "测量", "采集", "送检", "执行", "给予", "口服", "静脉"
    ]

    templates = [
        "{term1}检查{term2}，{action}结果如下：",
        "患者主诉{term1}，{action}相关{term2}。",
        "{action}{term1}及{term2}，{action}进一步{term3}。",
        "查体：{term1}{action}，{term2}正常。",
        "辅助检查：{term1}、{term2}、{term3}。",
    ]

    texts = []
    for i in range(n_records):
        template = random.choice(templates)
        text = template.format(
            term1=random.choice(medical_terms),
            term2=random.choice(medical_terms),
            term3=random.choice(medical_terms),
            action=random.choice(actions)
        )
        # 填充到指定长度
        while len(text) < text_length:
            text += f" {random.choice(medical_terms)}{random.choice(actions)}"
        texts.append(text[:text_length])

    return texts


def run_benchmarks(
    output_dir: str = ".benchmarks",
    data_size: int = 100,
    save_report: bool = True
) -> BenchmarkReport:
    """运行所有基准测试"""
    print(f"生成 {data_size} 条测试数据...")
    texts = generate_test_data(data_size, text_length=300)

    runner = BenchmarkRunner(output_dir)

    print("\n" + "=" * 60)
    print("基准测试 1: 向量化器性能比较")
    print("=" * 60)
    runner.compare_vectorizers(texts, max_features_list=[1000, 3000, 5000])

    print("\n" + "=" * 60)
    print("基准测试 2: 相似度计算性能比较")
    print("=" * 60)
    from vectorizer import TfidfVectorizerImpl
    vec = TfidfVectorizerImpl(max_features=min(3000, data_size * 3))
    vectors = vec.fit_transform(texts)
    runner.compare_similarity_methods(vectors, methods=['cosine', 'euclidean'])

    print("\n" + "=" * 60)
    print("基准测试 3: 树构建算法性能比较")
    print("=" * 60)
    from similarity import CosineSimilarity
    similarity = CosineSimilarity()
    matrix = similarity.compute_matrix(vectors)
    runner.benchmark_tree_builders(matrix, [f"record_{i}" for i in range(len(texts))])

    print("\n" + "=" * 60)
    print("基准测试 4: 规模扩展性测试")
    print("=" * 60)
    # 生成更多数据用于规模测试
    large_texts = generate_test_data(min(data_size * 2, 1000), text_length=300)
    runner.benchmark_scaling(large_texts, sizes=[10, 50, min(100, data_size)])

    print("\n" + "=" * 60)
    print("基准测试 5: 内存效率测试")
    print("=" * 60)
    runner.benchmark_memory_efficiency(texts[:min(100, data_size)], batch_sizes=[10, 50, 100])

    # 生成并保存报告
    report = runner.generate_report()

    if save_report:
        filepath = runner.save_report(report)
        print(f"\n报告已保存到: {filepath}")

    runner.print_summary(report)

    return report


def benchmark_main():
    """CLI 主函数"""
    parser = argparse.ArgumentParser(description='病历血缘追踪器性能基准测试')
    parser.add_argument('--output', default='.benchmarks', help='输出目录')
    parser.add_argument('--size', type=int, default=100, help='测试数据规模')
    parser.add_argument('--no-save', action='store_true', help='不保存报告')

    args = parser.parse_args()

    print("病历血缘追踪器 - 性能基准测试")
    print("=" * 60)

    report = run_benchmarks(
        output_dir=args.output,
        data_size=args.size,
        save_report=not args.no_save
    )


if __name__ == '__main__':
    benchmark_main()