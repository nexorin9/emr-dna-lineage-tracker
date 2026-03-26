"""
性能优化工具模块
提供生成器、惰性求值和内存优化工具
"""

import json
import pickle
import time
import gc
from pathlib import Path
from typing import List, Dict, Any, Optional, Iterator, Callable, TypeVar, Generic
from dataclasses import dataclass, field
from functools import wraps
import numpy as np

T = TypeVar('T')
U = TypeVar('U')


class LazyList(Generic[T]):
    """惰性列表 - 按需加载数据，避免一次性加载所有数据到内存"""

    def __init__(self, source: Callable[[], List[T]], max_cached: int = 100):
        """
        Args:
            source: 数据源函数
            max_cached: 最大缓存数量
        """
        self._source = source
        self._cached: List[T] = []
        self._loaded = False
        self._max_cached = max_cached

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self._cached = self._source()
            self._loaded = True

    def __len__(self) -> int:
        self._ensure_loaded()
        return len(self._cached)

    def __getitem__(self, index: int) -> T:
        self._ensure_loaded()
        return self._cached[index]

    def __iter__(self) -> Iterator[T]:
        self._ensure_loaded()
        return iter(self._cached)

    def slice(self, start: int, end: int) -> List[T]:
        """返回切片（惰性加载）"""
        self._ensure_loaded()
        return self._cached[start:end]

    def release(self) -> None:
        """释放缓存内存"""
        self._cached = []
        self._loaded = False
        gc.collect()


class GeneratorBatchProcessor(Generic[T]):
    """生成器批处理器 - 分批处理数据，减少内存占用"""

    def __init__(self, batch_size: int = 100):
        self.batch_size = batch_size

    def process(
        self,
        items: Iterator[T],
        process_fn: Callable[[List[T]], List[U]],
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> Iterator[U]:
        """分批处理生成器中的数据

        Args:
            items: 输入数据生成器
            process_fn: 处理函数，接收一个批次，返回结果列表
            progress_callback: 进度回调 (current, total)

        Yields:
            处理结果
        """
        batch: List[T] = []
        total_processed = 0

        for item in items:
            batch.append(item)

            if len(batch) >= self.batch_size:
                results = process_fn(batch)
                for result in results:
                    yield result
                total_processed += len(batch)
                if progress_callback:
                    progress_callback(total_processed, -1)  # -1 表示未知总数
                batch = []

        # 处理剩余的数据
        if batch:
            results = process_fn(batch)
            for result in results:
                yield result
            total_processed += len(batch)
            if progress_callback:
                progress_callback(total_processed, total_processed)


class ChunkedFileReader:
    """分块文件读取器 - 用于处理大型JSON/PKL文件"""

    def __init__(self, filepath: str, chunk_size: int = 1000):
        self.filepath = filepath
        self.chunk_size = chunk_size

    def read_chunks(self) -> Iterator[List[Dict[str, Any]]]:
        """分块读取文件"""
        path = Path(self.filepath)

        if path.suffix == '.json':
            yield from self._read_json_chunks()
        elif path.suffix == '.pkl':
            yield from self._read_pkl_chunks()
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")

    def _read_json_chunks(self) -> Iterator[List[Dict[str, Any]]]:
        """分块读取JSON文件"""
        with open(self.filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if isinstance(data, list):
            for i in range(0, len(data), self.chunk_size):
                yield data[i:i + self.chunk_size]
        elif isinstance(data, dict) and 'records' in data:
            records = data['records']
            for i in range(0, len(records), self.chunk_size):
                yield records[i:i + self.chunk_size]
        else:
            yield [data]

    def _read_pkl_chunks(self) -> Iterator[List[Dict[str, Any]]]:
        """分块读取Pickle文件"""
        with open(self.filepath, 'rb') as f:
            data = pickle.load(f)

        if isinstance(data, list):
            for i in range(0, len(data), self.chunk_size):
                yield data[i:i + self.chunk_size]
        elif isinstance(data, dict) and 'records' in data:
            records = data['records']
            for i in range(0, len(records), self.chunk_size):
                yield records[i:i + self.chunk_size]
        else:
            yield [data]


class MemoryEfficientMatrix:
    """内存高效矩阵 - 使用稀疏矩阵或分块存储"""

    def __init__(self, n_rows: int, n_cols: int, use_sparse: bool = True):
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.use_sparse = use_sparse

        if use_sparse:
            from scipy import sparse
            self._data = sparse.lil_matrix((n_rows, n_cols), dtype=np.float32)
        else:
            self._data = np.zeros((n_rows, n_cols), dtype=np.float32)

    def set(self, i: int, j: int, value: float) -> None:
        """设置元素值"""
        self._data[i, j] = value

    def get(self, i: int, j: int) -> float:
        """获取元素值"""
        return float(self._data[i, j])

    def to_dense(self) -> np.ndarray:
        """转换为密集矩阵"""
        if self.use_sparse:
            return self._data.toarray()
        return self._data

    def to_sparse(self):
        """转换为稀疏矩阵"""
        if self.use_sparse:
            from scipy import sparse
            return self._data.tocsr()
        from scipy import sparse
        return sparse.csr_matrix(self._data)


class StreamingSimilarityCalculator:
    """流式相似度计算器 - 分块计算，不占用大量内存"""

    def __init__(self, chunk_size: int = 500):
        self.chunk_size = chunk_size

    def compute_chunk_similarities(
        self,
        vectors: np.ndarray,
        threshold: float = 0.0,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> Iterator[tuple]:
        """流式计算相似度对

        Yields:
            (i, j, similarity) 元组
        """
        n = vectors.shape[0]

        for start_i in range(0, n, self.chunk_size):
            end_i = min(start_i + self.chunk_size, n)
            chunk_i = vectors[start_i:end_i]

            for start_j in range(start_i, n, self.chunk_size):
                end_j = min(start_j + self.chunk_size, n)
                chunk_j = vectors[start_j:end_j]

                # 计算这一块的相似度
                # 使用向量化的方式计算
                if start_i == start_j:
                    # 同一块，只计算上三角
                    sim_chunk = np.dot(chunk_i, chunk_j.T)
                    # 获取对角线偏移
                    diag_offset = 0
                else:
                    sim_chunk = np.dot(chunk_i, chunk_j.T)
                    diag_offset = start_i - start_j

                # 找出超过阈值的相似对
                rows, cols = np.where(sim_chunk >= threshold)

                for r, c in zip(rows, cols):
                    global_i = start_i + r
                    global_j = start_j + c
                    if global_i < global_j:  # 只返回上三角
                        yield (global_i, global_j, float(sim_chunk[r, c]))

            if progress_callback:
                progress_callback(end_i, n)

        gc.collect()


def profile_memory(func: Callable) -> Callable:
    """内存分析装饰器"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        gc.collect()
        import psutil
        process = psutil.Process()

        mem_before = process.memory_info().rss / 1024 / 1024
        tracemalloc_start = None

        try:
            import tracemalloc
            tracemalloc.start()
            tracemalloc_start = tracemalloc
        except ImportError:
            pass

        result = func(*args, **kwargs)

        if tracemalloc_start:
            current, peak = tracemalloc_start.get_traced_memory()
            tracemalloc_stop = tracemalloc_start.stop
            tracemalloc_stop()

            print(f"[Memory] {func.__name__}: "
                  f"Current: {current / 1024 / 1024:.2f}MB, "
                  f"Peak: {peak / 1024 / 1024:.2f}MB, "
                  f"Delta: {(current - mem_before * 1024 * 1024) / 1024 / 1024:.2f}MB")

        mem_after = process.memory_info().rss / 1024 / 1024
        print(f"[Memory] {func.__name__}: Before: {mem_before:.2f}MB, After: {mem_after:.2f}MB")

        return result

    return wrapper


def timeit(func: Callable) -> Callable:
    """计时装饰器"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"[Time] {func.__name__}: {elapsed:.4f}s")
        return result

    return wrapper


@dataclass
class PerformanceMetrics:
    """性能指标"""
    operation: str
    start_time: float = field(default_factory=time.perf_counter)
    end_time: Optional[float] = None
    duration: Optional[float] = None
    memory_before_mb: float = 0.0
    memory_after_mb: float = 0.0
    memory_peak_mb: float = 0.0
    items_processed: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def finish(self, items_processed: int = 0) -> None:
        """完成计时"""
        self.end_time = time.perf_counter()
        self.duration = self.end_time - self.start_time
        self.items_processed = items_processed

        try:
            import psutil
            process = psutil.Process()
            self.memory_after_mb = process.memory_info().rss / 1024 / 1024
        except ImportError:
            pass

    def to_dict(self) -> Dict[str, Any]:
        return {
            'operation': self.operation,
            'duration_sec': round(self.duration, 4) if self.duration else None,
            'memory_delta_mb': round(self.memory_after_mb - self.memory_before_mb, 2),
            'memory_peak_mb': round(self.memory_peak_mb, 2),
            'items_processed': self.items_processed,
            'throughput': round(self.items_processed / self.duration, 2) if self.duration and self.duration > 0 else None,
            'metadata': self.metadata
        }


class PerformanceMonitor:
    """性能监控器"""

    def __init__(self):
        self.metrics: List[PerformanceMetrics] = []
        self._current: Optional[PerformanceMetrics] = None

    def start(self, operation: str, metadata: Dict[str, Any] = None) -> PerformanceMetrics:
        """开始监控"""
        try:
            import psutil
            process = psutil.Process()
            mem_before = process.memory_info().rss / 1024 / 1024
        except ImportError:
            mem_before = 0.0

        metric = PerformanceMetrics(
            operation=operation,
            memory_before_mb=mem_before,
            metadata=metadata or {}
        )
        self._current = metric
        return metric

    def stop(self, items_processed: int = 0) -> PerformanceMetrics:
        """停止监控"""
        if self._current:
            self._current.finish(items_processed)
            self.metrics.append(self._current)
            self._current = None

        return self._current

    def get_summary(self) -> Dict[str, Any]:
        """获取性能摘要"""
        if not self.metrics:
            return {}

        total_time = sum(m.duration for m in self.metrics if m.duration)
        total_items = sum(m.items_processed for m in self.metrics)

        return {
            'total_operations': len(self.metrics),
            'total_time_sec': round(total_time, 4),
            'total_items_processed': total_items,
            'average_throughput': round(total_items / total_time, 2) if total_time > 0 else None,
            'operations': [m.to_dict() for m in self.metrics]
        }

    def save_report(self, filepath: str) -> None:
        """保存性能报告"""
        report = {
            'timestamp': time.time(),
            'summary': self.get_summary()
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)


class VectorizedOperations:
    """向量化操作工具类"""

    @staticmethod
    def batch_cosine_similarity(vectors: np.ndarray, batch_size: int = 1000) -> np.ndarray:
        """分批计算余弦相似度（内存优化）"""
        n = vectors.shape[0]
        result = np.zeros((n, n), dtype=np.float32)

        # 预计算范数
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized = vectors / norms

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            chunk = normalized[start:end]

            # 计算与所有向量的相似度
            sim = np.dot(chunk, normalized.T)
            result[start:end] = sim

            # 清理内存
            del chunk
            gc.collect()

        np.fill_diagonal(result, 1.0)
        return result

    @staticmethod
    def sparse_cosine_similarity(vectors: np.ndarray, batch_size: int = 1000) -> np.ndarray:
        """使用稀疏矩阵计算余弦相似度"""
        from scipy import sparse

        n = vectors.shape[0]

        # 转换为稀疏行矩阵
        if not sparse.issparse(vectors):
            vectors = sparse.csr_matrix(vectors)

        # 预计算范数
        norms = np.asarray(vectors.power(2).sum(axis=1)).flatten()
        norms = np.sqrt(norms)
        norms[norms == 0] = 1.0

        # 归一化
        # 性能优化：直接操作稀疏矩阵的data
        vectors_norm = vectors.copy()
        for i in range(n):
            start, end = vectors_norm.indptr[i], vectors_norm.indptr[i + 1]
            vectors_norm.data[start:end] /= norms[i]

        # 分批计算
        result = np.zeros((n, n), dtype=np.float32)

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            chunk = vectors_norm[start:end]

            sim = chunk.dot(vectors_norm.T).toarray()
            result[start:end] = sim

            del chunk
            gc.collect()

        np.fill_diagonal(result, 1.0)
        return result