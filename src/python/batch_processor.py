"""
批量分析处理模块
支持大规模病历数据的批量分析、分批加载、增量计算、并行处理和进度持久化
"""

import json
import pickle
import argparse
import os
import hashlib
import time
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Callable
from dataclasses import dataclass, field, asdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import cpu_count
import multiprocessing as mp

# 添加当前目录到路径以支持模块导入
_current_dir = os.path.dirname(os.path.abspath(__file__))
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)

import numpy as np
from scipy import sparse
from scipy.sparse import csr_matrix, lil_matrix


@dataclass
class BatchConfig:
    """批处理配置"""
    batch_size: int = 100  # 每批处理的记录数
    parallel: bool = False  # 是否启用并行计算
    num_workers: int = 0  # 并行工作进程数，0表示自动检测
    use_sparse: bool = True  # 是否使用稀疏矩阵
    checkpoint_interval: int = 10  # 多少批保存一次检查点
    checkpoint_file: str = ".analysis_checkpoint.json"  # 检查点文件路径


@dataclass
class AnalysisCheckpoint:
    """分析进度检查点"""
    total_records: int = 0
    processed_records: int = 0
    batch_size: int = 100
    current_batch: int = 0
    record_ids: List[str] = field(default_factory=list)
    vectorizer_state: Optional[str] = None  # 向量化器状态文件路径
    vectors_file: Optional[str] = None  # 已处理向量文件路径
    similarity_matrix_file: Optional[str] = None  # 相似度矩阵文件路径
    timestamp: float = field(default_factory=time.time)
    is_complete: bool = False


def get_chunk_processor(vectors: np.ndarray, method: str = 'cosine'):
    """获取用于并行处理的向量块计算函数"""
    from similarity import SimilarityFactory

    def process_chunk(args: Tuple[int, int, np.ndarray]) -> List[Tuple[int, int, float]]:
        """处理一个向量块，返回相似对列表"""
        start_idx, end_idx, other_vectors = args
        similarity_calc = SimilarityFactory.create(method)
        results = []

        for i in range(start_idx, end_idx):
            for j in range(len(other_vectors)):
                sim = similarity_calc.compute(vectors[i], other_vectors[j])
                if i != start_idx + j:  # 排除对角线
                    results.append((i, start_idx + j, sim))

        return results

    return process_chunk


def compute_similarity_chunk(args: Tuple[int, int, np.ndarray, np.ndarray, str]) -> List[Tuple[int, int, float]]:
    """计算向量块之间的相似度（用于并行处理）"""
    start_idx, end_idx, vec1, vec2, method = args
    from similarity import SimilarityFactory

    similarity_calc = SimilarityFactory.create(method)
    results = []

    for i in range(start_idx, end_idx):
        for j in range(vec2.shape[0]):
            if i != start_idx + j or start_idx != 0:  # 排除对角线（当比较不同块时）
                sim = similarity_calc.compute(vec1[i - start_idx], vec2[j])
                results.append((i, start_idx + j if start_idx == 0 else j, sim))

    return results


class BatchVectorizer:
    """批量向量化处理器"""

    def __init__(self, config: BatchConfig, method: str = 'tfidf', **kwargs):
        self.config = config
        self.method = method
        self.kwargs = kwargs
        self.vectorizer = None
        self.all_vectors = []
        self.all_record_ids = []

    def fit(self, texts: List[str]) -> "BatchVectorizer":
        """拟合向量化器（使用全部数据）"""
        from vectorizer import VectorizerFactory, extract_texts, load_records

        self.vectorizer = VectorizerFactory.create(self.method, **self.kwargs)
        self.vectorizer.fit(texts)
        return self

    def transform_batch(self, texts: List[str], record_ids: List[str]) -> Tuple[np.ndarray, List[str]]:
        """批量转换文本为向量"""
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit() first.")

        vectors = self.vectorizer.transform(texts)
        return vectors, record_ids

    def process_file_in_batches(
        self,
        input_path: str,
        output_dir: str,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> str:
        """分批处理文件并保存向量"""
        from vectorizer import load_records, extract_texts, VectorizerFactory

        records = load_records(input_path)
        total_records = len(records)
        self.all_record_ids = [r.get('id', f'record_{i}') for i, r in enumerate(records)]

        # 初始化向量化器
        self.vectorizer = VectorizerFactory.create(self.method, **self.kwargs)

        # 先用所有文本拟合向量化器
        all_texts = extract_texts(records)
        self.vectorizer.fit(all_texts)

        # 分批处理
        os.makedirs(output_dir, exist_ok=True)
        vectors_list = []
        batch_size = self.config.batch_size

        for batch_idx in range(0, total_records, batch_size):
            batch_records = records[batch_idx:batch_idx + batch_size]
            batch_texts = extract_texts(batch_records)
            batch_ids = [r.get('id', f'record_{batch_idx + i}') for i, r in enumerate(batch_records)]

            batch_vectors = self.vectorizer.transform(batch_texts)
            vectors_list.append(batch_vectors)

            if progress_callback:
                progress_callback(batch_idx + len(batch_texts), total_records)

        # 合并所有向量
        if vectors_list:
            self.all_vectors = np.vstack(vectors_list) if len(vectors_list) > 1 else vectors_list[0]
        else:
            self.all_vectors = np.array([])

        # 保存向量和向量化器
        vectors_path = os.path.join(output_dir, 'vectors.pkl')
        vectorizer_path = os.path.join(output_dir, 'vectorizer_model.pkl')

        with open(vectors_path, 'wb') as f:
            pickle.dump({
                'vectors': self.all_vectors,
                'record_ids': self.all_record_ids,
                'method': self.method
            }, f)

        self.vectorizer.save(vectorizer_path)

        return vectors_path

    def incremental_add(
        self,
        new_texts: List[str],
        new_record_ids: List[str]
    ) -> Tuple[np.ndarray, List[str]]:
        """增量添加新文本（保持已有向量化器）"""
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit() first.")

        new_vectors = self.vectorizer.transform(new_texts)
        return new_vectors, new_record_ids


class ParallelSimilarityCalculator:
    """并行相似度计算器"""

    def __init__(self, config: BatchConfig):
        self.config = config
        self.num_workers = config.num_workers if config.num_workers > 0 else max(1, cpu_count() - 1)

    def compute_similarity_matrix_parallel(
        self,
        vectors: np.ndarray,
        method: str = 'cosine',
        threshold: float = 0.0
    ) -> np.ndarray:
        """并行计算相似度矩阵"""
        n = vectors.shape[0]

        if self.config.use_sparse:
            similarity_matrix = lil_matrix((n, n), dtype=np.float32)
        else:
            similarity_matrix = np.zeros((n, n), dtype=np.float32)

        # 根据数据量和核心数决定是否真正并行
        if n < 50 or self.num_workers <= 1:
            return self._compute_sequential(vectors, method, threshold, similarity_matrix)

        # 分块并行计算
        chunk_size = max(10, n // (self.num_workers * 4))
        chunks = []

        for i in range(0, n, chunk_size):
            end_i = min(i + chunk_size, n)
            chunk_vectors = vectors[i:end_i]
            chunks.append((i, end_i, chunk_vectors, vectors, method))

        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            futures = [executor.submit(compute_similarity_chunk, chunk) for chunk in chunks]

            for future in as_completed(futures):
                try:
                    results = future.result()
                    for i, j, sim in results:
                        if sim >= threshold:
                            similarity_matrix[i, j] = sim
                            similarity_matrix[j, i] = sim
                except Exception as e:
                    print(f"Chunk processing error: {e}")

        # 设置对角线为1.0
        if self.config.use_sparse:
            similarity_matrix = similarity_matrix.tocsr()
            # 稀疏矩阵使用索引方式设置对角线
            n = similarity_matrix.shape[0]
            similarity_matrix[np.arange(n), np.arange(n)] = 1.0
        else:
            np.fill_diagonal(similarity_matrix, 1.0)

        return similarity_matrix

    def _compute_sequential(
        self,
        vectors: np.ndarray,
        method: str,
        threshold: float,
        similarity_matrix: np.ndarray
    ) -> np.ndarray:
        """顺序计算相似度矩阵"""
        from similarity import SimilarityFactory

        n = vectors.shape[0]
        similarity_calc = SimilarityFactory.create(method)

        for i in range(n):
            for j in range(i + 1, n):
                sim = similarity_calc.compute(vectors[i], vectors[j])
                if sim >= threshold:
                    similarity_matrix[i, j] = sim
                    similarity_matrix[j, i] = sim

        # 设置对角线为1.0
        if self.config.use_sparse and hasattr(similarity_matrix, 'tocsc'):
            similarity_matrix = similarity_matrix.tocsr()
            # 稀疏矩阵使用索引方式设置对角线
            n = similarity_matrix.shape[0]
            similarity_matrix[np.arange(n), np.arange(n)] = 1.0
        else:
            np.fill_diagonal(similarity_matrix, 1.0)

        return similarity_matrix

    def compute_incremental_similarity(
        self,
        existing_vectors: np.ndarray,
        new_vectors: np.ndarray,
        method: str = 'cosine',
        threshold: float = 0.0
    ) -> np.ndarray:
        """计算新增向量与现有向量的相似度"""
        from similarity import SimilarityFactory

        n_existing = existing_vectors.shape[0]
        n_new = new_vectors.shape[0]

        if self.config.use_sparse:
            similarity_matrix = lil_matrix((n_existing, n_new), dtype=np.float32)
        else:
            similarity_matrix = np.zeros((n_existing, n_new), dtype=np.float32)

        similarity_calc = SimilarityFactory.create(method)

        if self.config.parallel and n_new > 50:
            # 并行计算新增向量之间的相似度
            chunk_size = max(10, n_new // (self.num_workers * 4))
            chunks = []

            for i in range(0, n_new, chunk_size):
                end_i = min(i + chunk_size, n_new)
                chunk_vectors = new_vectors[i:end_i]
                chunks.append((i, end_i, chunk_vectors, new_vectors, method))

            with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
                futures = [executor.submit(compute_similarity_chunk, chunk) for chunk in chunks]

                for future in as_completed(futures):
                    try:
                        results = future.result()
                        for global_i, local_j, sim in results:
                            if sim >= threshold:
                                similarity_matrix[global_i, local_j] = sim
                    except Exception as e:
                        print(f"Chunk processing error: {e}")

            # 计算新增与现有的相似度（这部分通常较小，顺序计算即可）
            for i in range(n_existing):
                for j in range(n_new):
                    sim = similarity_calc.compute(existing_vectors[i], new_vectors[j])
                    if sim >= threshold:
                        similarity_matrix[i, j] = sim
        else:
            # 顺序计算
            for i in range(n_existing):
                for j in range(n_new):
                    sim = similarity_calc.compute(existing_vectors[i], new_vectors[j])
                    if sim >= threshold:
                        similarity_matrix[i, j] = sim

            # 新增向量之间的相似度
            for i in range(n_new):
                for j in range(i + 1, n_new):
                    sim = similarity_calc.compute(new_vectors[i], new_vectors[j])
                    if sim >= threshold:
                        # 这里需要扩展矩阵
                        pass

        if self.config.use_sparse and hasattr(similarity_matrix, 'tocsc'):
            similarity_matrix = similarity_matrix.tocsr()

        return similarity_matrix


class BatchProgressManager:
    """批量分析进度管理器"""

    def __init__(self, checkpoint_file: str):
        self.checkpoint_file = checkpoint_file
        self.checkpoint: Optional[AnalysisCheckpoint] = None

    def load_checkpoint(self) -> Optional[AnalysisCheckpoint]:
        """加载检查点"""
        if os.path.exists(self.checkpoint_file):
            try:
                with open(self.checkpoint_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    return AnalysisCheckpoint(**data)
            except Exception as e:
                print(f"加载检查点失败: {e}")
        return None

    def save_checkpoint(self, checkpoint: AnalysisCheckpoint) -> None:
        """保存检查点"""
        checkpoint.timestamp = time.time()
        with open(self.checkpoint_file, 'w', encoding='utf-8') as f:
            json.dump(asdict(checkpoint), f, indent=2, ensure_ascii=False)

    def clear_checkpoint(self) -> None:
        """清除检查点"""
        if os.path.exists(self.checkpoint_file):
            os.remove(self.checkpoint_file)


class BatchAnalysisPipeline:
    """批量分析流水线"""

    def __init__(self, config: BatchConfig):
        self.config = config
        self.progress_manager = BatchProgressManager(config.checkpoint_file)
        self.vectorizer = None
        self.similarity_calculator = None

    def run(
        self,
        input_path: str,
        output_dir: str,
        method: str = 'tfidf',
        similarity_method: str = 'cosine',
        threshold: float = 0.8,
        resume: bool = True,
        progress_callback: Optional[Callable[[str, int, int], None]] = None
    ) -> Dict[str, Any]:
        """运行批量分析流水线"""
        from vectorizer import load_records, extract_texts
        from similarity import load_vectors, save_similarity_matrix

        os.makedirs(output_dir, exist_ok=True)
        checkpoint_file = os.path.join(output_dir, self.config.checkpoint_file)
        self.progress_manager.checkpoint_file = checkpoint_file

        # 尝试恢复进度
        checkpoint = None
        if resume:
            checkpoint = self.progress_manager.load_checkpoint()

        if checkpoint and checkpoint.vectorizer_state:
            # 恢复模式：加载已有状态
            if progress_callback:
                progress_callback("正在恢复分析进度...", checkpoint.processed_records, checkpoint.total_records)

            # 加载向量化器状态
            with open(checkpoint.vectorizer_state, 'rb') as f:
                vectorizer_data = pickle.load(f)
                from vectorizer import VectorizerFactory
                self.vectorizer = VectorizerFactory.create(method)
                self.vectorizer.load(checkpoint.vectorizer_state)

            # 加载已有向量
            with open(checkpoint.vectors_file, 'rb') as f:
                vectors_data = pickle.load(f)
                existing_vectors = np.array(vectors_data['vectors'])
                existing_ids = vectors_data['record_ids']

            # 加载已有相似度矩阵
            if checkpoint.similarity_matrix_file and os.path.exists(checkpoint.similarity_matrix_file):
                with open(checkpoint.similarity_matrix_file, 'rb') as f:
                    sim_data = pickle.load(f)
                    similarity_matrix = np.array(sim_data['matrix'])
            else:
                similarity_matrix = None

            start_idx = checkpoint.processed_records

        else:
            # 新分析模式
            records = load_records(input_path)
            total_records = len(records)
            all_texts = extract_texts(records)
            all_ids = [r.get('id', f'record_{i}') for i, r in enumerate(records)]

            # 初始化向量化器
            from vectorizer import VectorizerFactory
            self.vectorizer = VectorizerFactory.create(method)
            self.vectorizer.fit(all_texts)

            # 保存向量化器
            vectorizer_path = os.path.join(output_dir, 'vectorizer_model.pkl')
            self.vectorizer.save(vectorizer_path)

            # 分批向量化
            batch_size = self.config.batch_size
            all_vectors = []
            existing_ids = []

            for batch_idx in range(0, total_records, batch_size):
                batch_records = records[batch_idx:batch_idx + batch_size]
                batch_texts = extract_texts(batch_records)
                batch_ids = [r.get('id', f'record_{batch_idx + i}') for i, r in enumerate(batch_records)]

                batch_vectors = self.vectorizer.transform(batch_texts)
                all_vectors.append(batch_vectors)
                existing_ids.extend(batch_ids)

                if progress_callback:
                    progress_callback("向量化中...", batch_idx + len(batch_texts), total_records)

                # 保存检查点
                if (batch_idx // batch_size + 1) % self.config.checkpoint_interval == 0:
                    checkpoint = AnalysisCheckpoint(
                        total_records=total_records,
                        processed_records=batch_idx + len(batch_texts),
                        batch_size=batch_size,
                        current_batch=batch_idx // batch_size,
                        record_ids=existing_ids,
                        vectorizer_state=vectorizer_path,
                        vectors_file=os.path.join(output_dir, 'vectors.pkl')
                    )
                    self.progress_manager.save_checkpoint(checkpoint)

            existing_vectors = np.vstack(all_vectors) if len(all_vectors) > 1 else all_vectors[0]

            # 保存向量
            vectors_path = os.path.join(output_dir, 'vectors.pkl')
            with open(vectors_path, 'wb') as f:
                pickle.dump({
                    'vectors': existing_vectors,
                    'record_ids': existing_ids
                }, f)

            checkpoint = AnalysisCheckpoint(
                total_records=total_records,
                processed_records=total_records,
                batch_size=batch_size,
                current_batch=total_records // batch_size,
                record_ids=existing_ids,
                vectorizer_state=vectorizer_path,
                vectors_file=vectors_path
            )
            self.progress_manager.save_checkpoint(checkpoint)

            similarity_matrix = None
            start_idx = 0

        # 计算相似度矩阵
        if similarity_matrix is None:
            if progress_callback:
                progress_callback("计算相似度矩阵...", 0, 1)

            self.similarity_calculator = ParallelSimilarityCalculator(self.config)

            if self.config.parallel:
                similarity_matrix = self.similarity_calculator.compute_similarity_matrix_parallel(
                    existing_vectors, similarity_method, threshold
                )
            else:
                from similarity import compute_similarity_matrix
                similarity_matrix = compute_similarity_matrix(
                    existing_vectors, similarity_method, threshold
                )

            # 保存相似度矩阵
            sim_path = os.path.join(output_dir, 'similarity_matrix.pkl')
            save_similarity_matrix(
                similarity_matrix,
                existing_ids,
                sim_path,
                method=similarity_method
            )

            # 更新检查点
            checkpoint.similarity_matrix_file = sim_path
            checkpoint.is_complete = True
            self.progress_manager.save_checkpoint(checkpoint)

        if progress_callback:
            progress_callback("完成", total_records, total_records)

        return {
            'vectors': existing_vectors,
            'record_ids': existing_ids,
            'similarity_matrix': similarity_matrix,
            'vectors_file': checkpoint.vectors_file,
            'similarity_file': checkpoint.similarity_matrix_file,
            'vectorizer_file': checkpoint.vectorizer_state
        }


def batch_main():
    """CLI 主函数"""
    parser = argparse.ArgumentParser(description='病历批量分析工具')
    parser.add_argument('--input', required=True, help='输入病历文件路径')
    parser.add_argument('--output', required=True, help='输出目录')
    parser.add_argument('--method', default='tfidf', choices=['tfidf', 'sentence-bert'],
                        help='向量化方法')
    parser.add_argument('--similarity-method', default='cosine',
                        choices=['cosine', 'euclidean', 'jaccard'],
                        help='相似度计算方法')
    parser.add_argument('--threshold', type=float, default=0.8,
                        help='相似度阈值')
    parser.add_argument('--batch-size', type=int, default=100,
                        help='批处理大小')
    parser.add_argument('--parallel', action='store_true',
                        help='启用并行计算')
    parser.add_argument('--workers', type=int, default=0,
                        help='并行工作进程数（0表示自动检测）')
    parser.add_argument('--no-sparse', action='store_true',
                        help='不使用稀疏矩阵')
    parser.add_argument('--no-resume', action='store_true',
                        help='不恢复进度，从头开始分析')
    parser.add_argument('--clear-checkpoint', action='store_true',
                        help='清除检查点并重新开始')

    args = parser.parse_args()

    config = BatchConfig(
        batch_size=args.batch_size,
        parallel=args.parallel,
        num_workers=args.workers,
        use_sparse=not args.no_sparse,
        checkpoint_file='.analysis_checkpoint.json'
    )

    pipeline = BatchAnalysisPipeline(config)

    if args.clear_checkpoint:
        checkpoint_file = os.path.join(args.output, config.checkpoint_file)
        if os.path.exists(checkpoint_file):
            os.remove(checkpoint_file)
        print("检查点已清除")

    def progress_callback(stage: str, current: int, total: int):
        if total > 0:
            pct = (current / total) * 100
            print(f"\r{stage}: {current}/{total} ({pct:.1f}%)", end='', flush=True)
        else:
            print(f"\r{stage}", end='', flush=True)

    result = pipeline.run(
        input_path=args.input,
        output_dir=args.output,
        method=args.method,
        similarity_method=args.similarity_method,
        threshold=args.threshold,
        resume=not args.no_resume,
        progress_callback=progress_callback
    )

    print(f"\n\n批量分析完成!")
    print(f"  - 记录数: {len(result['record_ids'])}")
    print(f"  - 向量维度: {result['vectors'].shape[1] if result['vectors'].ndim > 1 else 1}")
    print(f"  - 相似度矩阵: {result['similarity_file']}")


if __name__ == '__main__':
    batch_main()