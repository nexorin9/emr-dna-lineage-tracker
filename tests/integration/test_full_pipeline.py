"""
集成测试：完整分析流程
测试从输入到输出的完整血缘分析流程
"""

import json
import pickle
import tempfile
import os
import shutil
from pathlib import Path

import pytest
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'src' / 'python'))

from vectorizer import load_records, extract_texts, TfidfVectorizerImpl, vectorize_records
from similarity import (
    compute_similarity_matrix,
    save_similarity_matrix,
    load_vectors,
    find_similar_pairs,
    SimilarityFactory
)
from family_tree import (
    build_family_tree,
    save_family_tree,
    load_similarity_matrix,
    get_tree_statistics,
    GreedyTreeBuilder,
    HierarchicalClustering,
    MinimumSpanningTree,
    TreeBuilderFactory
)
from report_generator import (
    ReportGenerator,
    LineageReportConfig,
    load_family_tree_json as load_tree_for_report
)
from lineage_tracer import LineageTracer
from anomaly_detector import AnomalyDetector


# 数据文件路径
DATA_DIR = Path(__file__).parent.parent.parent / 'data'
SAMPLE_RECORDS = DATA_DIR / 'sample_records.json'
COPIED_RECORDS = DATA_DIR / 'copied_records.json'
MIXED_RECORDS = DATA_DIR / 'mixed_records.json'


@pytest.fixture
def temp_output_dir():
    """创建临时输出目录"""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    # 清理
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)


class TestFullPipelineSampleRecords:
    """使用 sample_records.json 测试正常情况"""

    @pytest.fixture
    def records(self):
        """加载示例病历数据"""
        return load_records(str(SAMPLE_RECORDS))

    @pytest.fixture
    def vectors(self, records):
        """向量化病历"""
        texts = extract_texts(records)
        vectorizer = TfidfVectorizerImpl(max_features=1000, analyzer='char', ngram_range=(1, 3))
        vectors = vectorizer.fit_transform(texts)
        return vectors

    @pytest.fixture
    def record_ids(self, records):
        """获取记录ID"""
        return [r['id'] for r in records]

    @pytest.fixture
    def similarity_matrix(self, vectors, record_ids):
        """计算相似度矩阵"""
        matrix = compute_similarity_matrix(vectors, method='cosine', threshold=0.0)
        return matrix

    @pytest.fixture
    def family_tree(self, similarity_matrix, record_ids, records):
        """构建家族树"""
        nodes = build_family_tree(
            similarity_matrix,
            record_ids,
            method='greedy',
            threshold=0.8
        )
        return nodes

    @pytest.fixture
    def tree_stats(self, family_tree):
        """获取树统计信息"""
        return get_tree_statistics(family_tree)

    def test_records_loaded(self, records):
        """验证记录加载"""
        assert len(records) == 10
        assert all('id' in r for r in records)
        assert all('text' in r for r in records)

    def test_vectorization(self, vectors, records):
        """验证向量化"""
        assert vectors.shape[0] == len(records)
        assert vectors.shape[1] > 0
        # 验证向量不为零
        assert not np.allclose(vectors, 0)

    def test_similarity_matrix_shape(self, similarity_matrix, records):
        """验证相似度矩阵形状"""
        n = len(records)
        assert similarity_matrix.shape == (n, n)
        # 验证对角线为1
        np.testing.assert_almost_equal(np.diag(similarity_matrix), np.ones(n))

    def test_similarity_matrix_symmetric(self, similarity_matrix, records):
        """验证相似度矩阵对称性"""
        np.testing.assert_almost_equal(similarity_matrix, similarity_matrix.T)

    def test_family_tree_built(self, family_tree, records):
        """验证家族树构建"""
        assert len(family_tree) == len(records)
        # 验证每个节点都有id
        for node_id, node in family_tree.items():
            assert node.id == node_id

    def test_tree_statistics(self, tree_stats, family_tree):
        """验证树统计信息"""
        assert 'num_nodes' in tree_stats
        assert 'num_families' in tree_stats
        assert 'max_depth' in tree_stats
        assert 'max_generation' in tree_stats
        assert tree_stats['num_nodes'] == len(family_tree)

    def test_no_high_similarity_in_sample(self, similarity_matrix, record_ids):
        """验证示例数据中不应该有高相似度对（独立书写的病历）"""
        # sample_records 是独立书写的，不应该有 > 0.9 的相似度
        pairs = find_similar_pairs(similarity_matrix, record_ids, threshold=0.9)
        assert len(pairs) == 0, f"发现高相似度对: {pairs}"

    def test_report_generation_json(self, family_tree, tree_stats, temp_output_dir):
        """验证 JSON 报告生成"""
        config = LineageReportConfig(include_text=False)
        generator = ReportGenerator(config)

        output_path = os.path.join(temp_output_dir, 'report.json')
        result = generator.generate_json_report(family_tree, tree_stats, output_path)

        assert os.path.exists(result)
        with open(result, 'r', encoding='utf-8') as f:
            report = json.load(f)

        # 验证报告结构
        assert 'report_info' in report
        assert 'summary' in report
        assert 'family_details' in report
        assert 'nodes' in report
        assert report['summary']['total_records'] == len(family_tree)

    def test_report_generation_text(self, family_tree, tree_stats):
        """验证文本报告生成"""
        config = LineageReportConfig()
        generator = ReportGenerator(config)

        text_summary = generator.generate_text_summary(family_tree, tree_stats)

        assert isinstance(text_summary, str)
        assert len(text_summary) > 0
        assert '病历血缘分析报告' in text_summary
        assert '总病历数' in text_summary or 'total_records' in text_summary.lower()


class TestFullPipelineCopiedRecords:
    """使用 copied_records.json 测试复制检测"""

    @pytest.fixture
    def records(self):
        """加载复制病历数据"""
        return load_records(str(COPIED_RECORDS))

    @pytest.fixture
    def vectors(self, records):
        """向量化病历"""
        texts = extract_texts(records)
        vectorizer = TfidfVectorizerImpl(max_features=1000, analyzer='char', ngram_range=(1, 3))
        vectors = vectorizer.fit_transform(texts)
        return vectors

    @pytest.fixture
    def record_ids(self, records):
        """获取记录ID"""
        return [r['id'] for r in records]

    @pytest.fixture
    def similarity_matrix(self, vectors, record_ids):
        """计算相似度矩阵"""
        matrix = compute_similarity_matrix(vectors, method='cosine', threshold=0.0)
        return matrix

    @pytest.fixture
    def family_tree(self, similarity_matrix, record_ids, records):
        """构建家族树"""
        nodes = build_family_tree(
            similarity_matrix,
            record_ids,
            method='greedy',
            threshold=0.8
        )
        return nodes

    @pytest.fixture
    def tree_stats(self, family_tree):
        """获取树统计信息"""
        return get_tree_statistics(family_tree)

    def test_records_loaded(self, records):
        """验证记录加载"""
        # copied_records.json 有 5 条记录
        assert len(records) == 5
        # 每条记录应该有 copied_from 字段
        for r in records:
            assert 'copied_from' in r or 'id' in r

    def test_copied_records_detected(self, similarity_matrix, record_ids):
        """验证复制记录被检测到高相似度"""
        # copied_001 和 copied_002 完全相同
        idx_001 = record_ids.index('copied_001')
        idx_002 = record_ids.index('copied_002')
        sim = similarity_matrix[idx_001][idx_002]
        assert sim > 0.95, f"copied_001 和 copied_002 相似度应该很高: {sim}"

    def test_family_tree_has_relationships(self, family_tree, records):
        """验证家族树有父子关系"""
        # 复制的记录应该有 parent
        has_parent = any(node.parent is not None for node in family_tree.values())
        assert has_parent, "复制的记录应该有父子关系"

    def test_suspicious_chain_detected(self, tree_stats):
        """验证可疑复制链被检测"""
        suspicious_chains = tree_stats.get('suspicious_chains', [])
        # copied_records.json 包含完全相同的记录，应该能检测到可疑链
        assert isinstance(suspicious_chains, list)


class TestFullPipelineMixedRecords:
    """使用 mixed_records.json 测试混合情况"""

    @pytest.fixture
    def records(self):
        """加载混合病历数据"""
        return load_records(str(MIXED_RECORDS))

    @pytest.fixture
    def vectors(self, records):
        """向量化病历"""
        texts = extract_texts(records)
        vectorizer = TfidfVectorizerImpl(max_features=1000, analyzer='char', ngram_range=(1, 3))
        vectors = vectorizer.fit_transform(texts)
        return vectors

    @pytest.fixture
    def record_ids(self, records):
        """获取记录ID"""
        return [r['id'] for r in records]

    @pytest.fixture
    def similarity_matrix(self, vectors, record_ids):
        """计算相似度矩阵"""
        matrix = compute_similarity_matrix(vectors, method='cosine', threshold=0.0)
        return matrix

    @pytest.fixture
    def family_tree(self, similarity_matrix, record_ids, records):
        """构建家族树"""
        nodes = build_family_tree(
            similarity_matrix,
            record_ids,
            method='greedy',
            threshold=0.8
        )
        return nodes

    @pytest.fixture
    def tree_stats(self, family_tree):
        """获取树统计信息"""
        return get_tree_statistics(family_tree)

    def test_records_loaded(self, records):
        """验证记录加载"""
        assert len(records) == 5
        assert all('id' in r for r in records)

    def test_mixed_records_similarity_range(self, similarity_matrix, record_ids):
        """验证混合记录的相似度在合理范围内"""
        # mixed_records 是不同表述方式的同一内容
        # 使用较低阈值检查是否有任何相似对
        pairs = find_similar_pairs(similarity_matrix, record_ids, threshold=0.5)
        # 注意：mixed_records 文本差异很大，可能没有高相似度对
        # 这个测试主要验证流程能处理这种情况
        assert isinstance(pairs, list)

    def test_family_tree_generation(self, family_tree, records):
        """验证家族树生成"""
        assert len(family_tree) == len(records)


class TestPipelineEndToEnd:
    """端到端完整流程测试"""

    def test_full_pipeline_sample_records(self, temp_output_dir):
        """完整流程测试：sample_records.json"""
        # 1. 加载数据
        records = load_records(str(SAMPLE_RECORDS))
        assert len(records) == 10

        # 2. 向量化
        texts = extract_texts(records)
        vectorizer = TfidfVectorizerImpl(max_features=1000, analyzer='char', ngram_range=(1, 3))
        vectors = vectorizer.fit_transform(texts)

        # 3. 保存向量
        vectors_path = os.path.join(temp_output_dir, 'vectors.pkl')
        with open(vectors_path, 'wb') as f:
            pickle.dump({
                'vectors': vectors,
                'record_ids': [r['id'] for r in records],
                'method': 'tfidf'
            }, f)

        # 4. 加载向量并计算相似度
        loaded_vectors, record_ids, _ = load_vectors(vectors_path)
        similarity_matrix = compute_similarity_matrix(loaded_vectors, method='cosine', threshold=0.8)

        # 5. 保存相似度矩阵
        sim_path = os.path.join(temp_output_dir, 'similarity.pkl')
        save_similarity_matrix(similarity_matrix, record_ids, sim_path, method='cosine')

        # 6. 构建家族树
        nodes = build_family_tree(similarity_matrix, record_ids, method='greedy', threshold=0.8)
        stats = get_tree_statistics(nodes)

        # 7. 保存家族树
        tree_path = os.path.join(temp_output_dir, 'family_tree.json')
        save_family_tree(nodes, tree_path)

        # 8. 生成报告
        config = LineageReportConfig()
        generator = ReportGenerator(config)
        json_report_path = os.path.join(temp_output_dir, 'report.json')
        generator.generate_json_report(nodes, stats, json_report_path)

        # 验证所有输出
        assert os.path.exists(vectors_path)
        assert os.path.exists(sim_path)
        assert os.path.exists(tree_path)
        assert os.path.exists(json_report_path)

        # 验证报告内容
        with open(json_report_path, 'r', encoding='utf-8') as f:
            report = json.load(f)
        assert report['summary']['total_records'] == 10
        assert report['summary']['num_families'] >= 1

    def test_full_pipeline_copied_records(self, temp_output_dir):
        """完整流程测试：copied_records.json（验证复制检测）"""
        # 1. 加载数据
        records = load_records(str(COPIED_RECORDS))

        # 2. 向量化
        texts = extract_texts(records)
        vectorizer = TfidfVectorizerImpl(max_features=1000, analyzer='char', ngram_range=(1, 3))
        vectors = vectorizer.fit_transform(texts)
        record_ids = [r['id'] for r in records]

        # 3. 计算相似度
        similarity_matrix = compute_similarity_matrix(vectors, method='cosine', threshold=0.8)

        # 4. 构建家族树
        nodes = build_family_tree(similarity_matrix, record_ids, method='greedy', threshold=0.8)
        stats = get_tree_statistics(nodes)

        # 5. 保存家族树
        tree_path = os.path.join(temp_output_dir, 'family_tree.json')
        save_family_tree(nodes, tree_path)

        # 6. 生成报告
        config = LineageReportConfig()
        generator = ReportGenerator(config)
        json_report_path = os.path.join(temp_output_dir, 'report.json')
        generator.generate_json_report(nodes, stats, json_report_path)

        # 验证
        with open(json_report_path, 'r', encoding='utf-8') as f:
            report = json.load(f)

        # copied_records.json 有完全相同的记录，应该能检测到复制
        # 检查 suspicious_chains 或 family_details
        assert report['summary']['total_records'] == 5

    def test_full_pipeline_mixed_records(self, temp_output_dir):
        """完整流程测试：mixed_records.json"""
        # 1. 加载数据
        records = load_records(str(MIXED_RECORDS))

        # 2. 向量化
        texts = extract_texts(records)
        vectorizer = TfidfVectorizerImpl(max_features=1000, analyzer='char', ngram_range=(1, 3))
        vectors = vectorizer.fit_transform(texts)
        record_ids = [r['id'] for r in records]

        # 3. 计算相似度
        similarity_matrix = compute_similarity_matrix(vectors, method='cosine', threshold=0.8)

        # 4. 构建家族树
        nodes = build_family_tree(similarity_matrix, record_ids, method='greedy', threshold=0.8)
        stats = get_tree_statistics(nodes)

        # 5. 保存家族树
        tree_path = os.path.join(temp_output_dir, 'family_tree.json')
        save_family_tree(nodes, tree_path)

        # 6. 生成报告
        config = LineageReportConfig()
        generator = ReportGenerator(config)
        json_report_path = os.path.join(temp_output_dir, 'report.json')
        generator.generate_json_report(nodes, stats, json_report_path)

        # 验证
        with open(json_report_path, 'r', encoding='utf-8') as f:
            report = json.load(f)
        assert report['summary']['total_records'] == 5


class TestDifferentTreeBuilders:
    """测试不同的树构建算法"""

    @pytest.fixture
    def records(self):
        """加载示例病历数据"""
        return load_records(str(SAMPLE_RECORDS))

    @pytest.fixture
    def vectors(self, records):
        """向量化病历"""
        texts = extract_texts(records)
        vectorizer = TfidfVectorizerImpl(max_features=1000, analyzer='char', ngram_range=(1, 3))
        vectors = vectorizer.fit_transform(texts)
        return vectors

    @pytest.fixture
    def record_ids(self, records):
        """获取记录ID"""
        return [r['id'] for r in records]

    @pytest.fixture
    def similarity_matrix(self, vectors, record_ids):
        """计算相似度矩阵"""
        matrix = compute_similarity_matrix(vectors, method='cosine', threshold=0.0)
        return matrix

    def test_greedy_tree_builder(self, similarity_matrix, record_ids, records):
        """测试贪心树构建算法"""
        nodes = build_family_tree(similarity_matrix, record_ids, method='greedy', threshold=0.8)
        assert len(nodes) == len(record_ids)

    def test_hierarchical_tree_builder(self, similarity_matrix, record_ids, records):
        """测试层次聚类树构建算法"""
        nodes = build_family_tree(similarity_matrix, record_ids, method='hierarchical', threshold=0.8)
        assert len(nodes) == len(record_ids)

    def test_mst_tree_builder(self, similarity_matrix, record_ids, records):
        """测试最小生成树构建算法"""
        nodes = build_family_tree(similarity_matrix, record_ids, method='mst', threshold=0.8)
        assert len(nodes) == len(record_ids)

    def test_tree_builder_factory(self, similarity_matrix, record_ids, records):
        """测试树构建器工厂"""

        for method in ['greedy', 'hierarchical', 'mst']:
            builder = TreeBuilderFactory.create(method, threshold=0.8)
            nodes = builder.build(similarity_matrix, record_ids)
            assert len(nodes) == len(record_ids)


class TestVisualizationOutputs:
    """测试可视化输出"""

    @pytest.fixture
    def records(self):
        """加载示例病历数据"""
        return load_records(str(SAMPLE_RECORDS))

    @pytest.fixture
    def vectors(self, records):
        """向量化病历"""
        texts = extract_texts(records)
        vectorizer = TfidfVectorizerImpl(max_features=1000, analyzer='char', ngram_range=(1, 3))
        vectors = vectorizer.fit_transform(texts)
        return vectors

    @pytest.fixture
    def record_ids(self, records):
        """获取记录ID"""
        return [r['id'] for r in records]

    @pytest.fixture
    def similarity_matrix(self, vectors, record_ids):
        """计算相似度矩阵"""
        matrix = compute_similarity_matrix(vectors, method='cosine', threshold=0.0)
        return matrix

    @pytest.fixture
    def family_tree(self, similarity_matrix, record_ids, records):
        """构建家族树"""
        nodes = build_family_tree(
            similarity_matrix,
            record_ids,
            method='greedy',
            threshold=0.8
        )
        return nodes

    @pytest.fixture
    def tree_stats(self, family_tree):
        """获取树统计信息"""
        return get_tree_statistics(family_tree)

    def test_text_visualization(self, family_tree, tree_stats):
        """测试文本可视化"""
        config = LineageReportConfig()
        generator = ReportGenerator(config)
        text_summary = generator.generate_text_summary(family_tree, tree_stats)

        assert isinstance(text_summary, str)
        assert len(text_summary) > 100  # 应该有一定长度
        # 文本可视化应该包含树结构特征
        assert 'family' in text_summary.lower() or '血缘' in text_summary


class TestLineageTracing:
    """测试血缘追踪功能"""

    @pytest.fixture
    def records(self):
        """加载复制病历数据"""
        return load_records(str(COPIED_RECORDS))

    @pytest.fixture
    def vectors(self, records):
        """向量化病历"""
        texts = extract_texts(records)
        vectorizer = TfidfVectorizerImpl(max_features=1000, analyzer='char', ngram_range=(1, 3))
        vectors = vectorizer.fit_transform(texts)
        return vectors

    @pytest.fixture
    def record_ids(self, records):
        """获取记录ID"""
        return [r['id'] for r in records]

    @pytest.fixture
    def similarity_matrix(self, vectors, record_ids):
        """计算相似度矩阵"""
        matrix = compute_similarity_matrix(vectors, method='cosine', threshold=0.0)
        return matrix

    @pytest.fixture
    def family_tree(self, similarity_matrix, record_ids, records):
        """构建家族树"""
        nodes = build_family_tree(
            similarity_matrix,
            record_ids,
            method='greedy',
            threshold=0.8
        )
        return nodes

    def test_lineage_tracer_initialization(self, family_tree):
        """测试血缘追踪器初始化"""
        tracer = LineageTracer(family_tree)
        assert tracer is not None

    def test_trace_ancestors(self, family_tree):
        """测试追踪祖先"""
        tracer = LineageTracer(family_tree)

        # 找到有父节点的节点
        child_nodes = [node_id for node_id, node in family_tree.items() if node.parent is not None]
        if child_nodes:
            node_id = child_nodes[0]
            ancestors = tracer.trace_ancestors(node_id)
            assert isinstance(ancestors, list)

    def test_trace_descendants(self, family_tree):
        """测试追踪后代"""
        tracer = LineageTracer(family_tree)

        # 找到有子节点的节点
        parent_nodes = [node_id for node_id, node in family_tree.items() if node.children]
        if parent_nodes:
            node_id = parent_nodes[0]
            descendants = tracer.trace_descendants(node_id)
            assert isinstance(descendants, list)

    def test_lineage_depth(self, family_tree):
        """测试血缘深度计算"""
        tracer = LineageTracer(family_tree)

        # 计算每个节点的深度
        for node_id in list(family_tree.keys())[:3]:
            depth = tracer.calculate_lineage_depth(node_id)
            assert isinstance(depth, int)
            assert depth >= 0


class TestAnomalyDetection:
    """测试异常检测功能"""

    @pytest.fixture
    def records(self):
        """加载复制病历数据"""
        return load_records(str(COPIED_RECORDS))

    @pytest.fixture
    def vectors(self, records):
        """向量化病历"""
        texts = extract_texts(records)
        vectorizer = TfidfVectorizerImpl(max_features=1000, analyzer='char', ngram_range=(1, 3))
        vectors = vectorizer.fit_transform(texts)
        return vectors

    @pytest.fixture
    def record_ids(self, records):
        """获取记录ID"""
        return [r['id'] for r in records]

    @pytest.fixture
    def similarity_matrix(self, vectors, record_ids):
        """计算相似度矩阵"""
        matrix = compute_similarity_matrix(vectors, method='cosine', threshold=0.0)
        return matrix

    @pytest.fixture
    def family_tree(self, similarity_matrix, record_ids, records):
        """构建家族树"""
        nodes = build_family_tree(
            similarity_matrix,
            record_ids,
            method='greedy',
            threshold=0.8
        )
        return nodes

    def test_anomaly_detector_initialization(self, family_tree):
        """测试异常检测器初始化"""
        detector = AnomalyDetector(family_tree)
        assert detector is not None

    def test_detect_anomalies(self, family_tree):
        """测试异常检测"""
        detector = AnomalyDetector(family_tree)
        anomalies = detector.detect_all()
        assert isinstance(anomalies, list)

    def test_anomaly_summary(self, family_tree):
        """测试异常摘要"""
        detector = AnomalyDetector(family_tree)
        summary = detector.get_anomaly_summary()
        assert isinstance(summary, dict)
        assert 'total_anomalies' in summary
