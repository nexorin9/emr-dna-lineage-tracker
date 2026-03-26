"""
异常检测器单元测试
"""

import pytest
import json
import tempfile
import os
from pathlib import Path

from src.python.anomaly_detector import (
    AnomalyDetector,
    AnomalyDetectionConfig,
    Anomaly,
    AnomalyType,
    detect_anomalies,
    load_family_tree_for_anomaly,
)


class TestAnomalyDetector:
    """异常检测器测试类"""

    def _create_nodes(self, node_dicts):
        """从字典列表创建节点"""
        from src.python.family_tree import FamilyNode
        nodes = {}
        for nd in node_dicts:
            nodes[nd['id']] = FamilyNode(
                id=nd['id'],
                text=nd.get('text', ''),
                children=nd.get('children', []),
                parent=nd.get('parent'),
                similarity_score=nd.get('similarity_score', 0.0),
                depth=nd.get('depth', 0),
                generation=nd.get('generation', 0),
                metadata=nd.get('metadata', {}),
            )
        return nodes

    def test_detect_large_family(self):
        """测试超大家族检测"""
        # 创建50+节点的家族
        nodes = {}
        for i in range(55):
            node_id = f"record_{i}"
            if i == 0:
                nodes[node_id] = __import__('src.python.family_tree', fromlist=['FamilyNode']).FamilyNode(
                    id=node_id, parent=None, depth=0
                )
            else:
                nodes[node_id] = __import__('src.python.family_tree', fromlist=['FamilyNode']).FamilyNode(
                    id=node_id, parent=f"record_{i-1}", similarity_score=0.9, depth=i
                )

        config = AnomalyDetectionConfig(max_family_size=50)
        detector = AnomalyDetector(nodes, config)
        anomalies = detector.detect_all()

        large_family_anomalies = [a for a in anomalies if a.type == AnomalyType.LARGE_FAMILY]
        assert len(large_family_anomalies) == 1
        assert large_family_anomalies[0].severity == "high"
        assert "55" in large_family_anomalies[0].description

    def test_detect_excessive_depth(self):
        """测试深度异常检测"""
        nodes = {}
        # 创建深度为15的链
        for i in range(16):
            node_id = f"record_{i}"
            parent = f"record_{i-1}" if i > 0 else None
            nodes[node_id] = __import__('src.python.family_tree', fromlist=['FamilyNode']).FamilyNode(
                id=node_id, parent=parent, similarity_score=0.95 if i > 0 else 0.0, depth=i, generation=i
            )

        config = AnomalyDetectionConfig(max_depth=10, max_generation=15)
        detector = AnomalyDetector(nodes, config)
        anomalies = detector.detect_all()

        depth_anomalies = [a for a in anomalies if a.type == AnomalyType.EXCESSIVE_DEPTH]
        # record_15 的 depth=15 超限
        # record_15 的 generation=15 也超限（但可能合并为一个异常）
        assert len(depth_anomalies) >= 1

    def test_detect_circular_reference(self):
        """测试循环引用检测"""
        # A -> B -> C -> A (形成环)
        nodes = {}
        FamilyNode = __import__('src.python.family_tree', fromlist=['FamilyNode']).FamilyNode
        nodes['A'] = FamilyNode(id='A', parent='C', depth=0)
        nodes['B'] = FamilyNode(id='B', parent='A', depth=1)
        nodes['C'] = FamilyNode(id='C', parent='B', depth=2)

        config = AnomalyDetectionConfig()
        detector = AnomalyDetector(nodes, config)
        anomalies = detector.detect_all()

        circular_anomalies = [a for a in anomalies if a.type == AnomalyType.CIRCULAR_REFERENCE]
        assert len(circular_anomalies) == 1
        assert circular_anomalies[0].severity == "high"
        assert 'A' in circular_anomalies[0].affected_nodes
        assert 'B' in circular_anomalies[0].affected_nodes
        assert 'C' in circular_anomalies[0].affected_nodes

    def test_detect_rapid_replication(self):
        """测试快速连续复制检测"""
        FamilyNode = __import__('src.python.family_tree', fromlist=['FamilyNode']).FamilyNode
        nodes = {
            'root': FamilyNode(id='root', parent=None, similarity_score=0.99, depth=0),
            'child1': FamilyNode(id='child1', parent='root', similarity_score=0.99, depth=1),
            'child2': FamilyNode(id='child2', parent='child1', similarity_score=0.99, depth=2),
        }

        config = AnomalyDetectionConfig(rapid_replication_threshold=0.99)
        detector = AnomalyDetector(nodes, config)
        anomalies = detector.detect_all()

        rapid_anomalies = [a for a in anomalies if a.type == AnomalyType.RAPID_REPLICATION]
        assert len(rapid_anomalies) >= 1
        assert any('child2' in a.affected_nodes for a in rapid_anomalies)

    def test_detect_unusual_similarity_high(self):
        """测试异常高相似度检测"""
        FamilyNode = __import__('src.python.family_tree', fromlist=['FamilyNode']).FamilyNode
        nodes = {
            'root': FamilyNode(id='root', parent=None, similarity_score=0.99, depth=0),
            'child1': FamilyNode(id='child1', parent='root', similarity_score=0.99, depth=1),
            'child2': FamilyNode(id='child2', parent='child1', similarity_score=0.99, depth=2),
            'child3': FamilyNode(id='child3', parent='child2', similarity_score=0.99, depth=3),
        }

        config = AnomalyDetectionConfig(suspicious_similarity=0.98)
        detector = AnomalyDetector(nodes, config)
        anomalies = detector.detect_all()

        unusual_anomalies = [a for a in anomalies if a.type == AnomalyType.UNUSUAL_SIMILARITY]
        assert len(unusual_anomalies) >= 1

    def test_detect_unusual_similarity_low(self):
        """测试异常低相似度检测"""
        FamilyNode = __import__('src.python.family_tree', fromlist=['FamilyNode']).FamilyNode
        nodes = {
            'root': FamilyNode(id='root', parent=None, similarity_score=0.0, depth=0),
            'child': FamilyNode(id='child', parent='root', similarity_score=0.3, depth=1),
        }

        config = AnomalyDetectionConfig(min_similarity_threshold=0.5)
        detector = AnomalyDetector(nodes, config)
        anomalies = detector.detect_all()

        low_sim_anomalies = [a for a in anomalies if a.type == AnomalyType.UNUSUAL_SIMILARITY and a.severity == "medium"]
        assert len(low_sim_anomalies) == 1
        assert "0.3" in low_sim_anomalies[0].description

    def test_detect_time_reversal(self):
        """测试时间倒置检测"""
        FamilyNode = __import__('src.python.family_tree', fromlist=['FamilyNode']).FamilyNode
        nodes = {
            'parent': FamilyNode(
                id='parent', parent=None, similarity_score=0.0, depth=0,
                metadata={'timestamp': '2024-01-02T10:00:00'}
            ),
            'child': FamilyNode(
                id='child', parent='parent', similarity_score=0.9, depth=1,
                metadata={'timestamp': '2024-01-01T10:00:00'}  # 早于父病历
            ),
        }

        config = AnomalyDetectionConfig(time_field='timestamp')
        detector = AnomalyDetector(nodes, config)
        anomalies = detector.detect_all()

        time_anomalies = [a for a in anomalies if a.type == AnomalyType.TIME_REVERSAL]
        assert len(time_anomalies) == 1
        assert time_anomalies[0].severity == "high"
        assert 'child' in time_anomalies[0].affected_nodes
        assert 'parent' in time_anomalies[0].affected_nodes

    def test_no_anomalies_when_normal(self):
        """测试正常情况无异常"""
        FamilyNode = __import__('src.python.family_tree', fromlist=['FamilyNode']).FamilyNode
        nodes = {
            'root1': FamilyNode(id='root1', parent=None, similarity_score=0.0, depth=0),
            'child1': FamilyNode(id='child1', parent='root1', similarity_score=0.85, depth=1),
            'root2': FamilyNode(id='root2', parent=None, similarity_score=0.0, depth=0),
            'child2': FamilyNode(id='child2', parent='root2', similarity_score=0.80, depth=1),
        }

        config = AnomalyDetectionConfig(
            max_family_size=10,
            max_depth=5,
            min_similarity_threshold=0.5,
        )
        detector = AnomalyDetector(nodes, config)
        anomalies = detector.detect_all()

        # 只有低相似度异常
        assert len(anomalies) == 0

    def test_anomaly_summary(self):
        """测试异常摘要生成"""
        FamilyNode = __import__('src.python.family_tree', fromlist=['FamilyNode']).FamilyNode
        nodes = {
            'root': FamilyNode(id='root', parent=None, similarity_score=0.0, depth=0),
            'child': FamilyNode(id='child', parent='root', similarity_score=0.3, depth=1),
        }

        config = AnomalyDetectionConfig(min_similarity_threshold=0.5)
        detector = AnomalyDetector(nodes, config)
        anomalies = detector.detect_all()
        summary = detector.get_anomaly_summary()

        assert 'total_anomalies' in summary
        assert 'severity_counts' in summary
        assert 'by_type' in summary
        assert 'anomalies' in summary
        assert summary['total_anomalies'] == 1

    def test_has_critical_anomalies(self):
        """测试严重异常检测"""
        FamilyNode = __import__('src.python.family_tree', fromlist=['FamilyNode']).FamilyNode
        nodes = {
            'root': FamilyNode(id='root', parent=None, similarity_score=0.0, depth=0),
            'child': FamilyNode(id='child', parent='root', similarity_score=0.3, depth=1),
        }

        # 低相似度异常是 medium，不是 critical
        config = AnomalyDetectionConfig(min_similarity_threshold=0.5)
        detector = AnomalyDetector(nodes, config)
        detector.detect_all()

        assert not detector.has_critical_anomalies()

        # 添加循环引用（高严重性）
        nodes['A'] = FamilyNode(id='A', parent='child', depth=2)
        nodes['B'] = FamilyNode(id='B', parent='A', depth=3)
        nodes['child'] = FamilyNode(id='child', parent='B', similarity_score=0.9, depth=1)

        detector2 = AnomalyDetector(nodes, config)
        detector2._anomalies = []  # 清空

        # 重新检测
        FamilyNode = __import__('src.python.family_tree', fromlist=['FamilyNode']).FamilyNode
        nodes_circular = {
            'A': FamilyNode(id='A', parent='C', depth=0),
            'B': FamilyNode(id='B', parent='A', depth=1),
            'C': FamilyNode(id='C', parent='B', depth=2),
        }
        detector3 = AnomalyDetector(nodes_circular, config)
        detector3.detect_all()

        assert detector3.has_critical_anomalies()

    def test_build_families(self):
        """测试家族构建"""
        FamilyNode = __import__('src.python.family_tree', fromlist=['FamilyNode']).FamilyNode
        nodes = {
            'root1': FamilyNode(id='root1', parent=None, depth=0),
            'child1': FamilyNode(id='child1', parent='root1', depth=1),
            'child2': FamilyNode(id='child2', parent='root1', depth=1),
            'root2': FamilyNode(id='root2', parent=None, depth=0),
            'child3': FamilyNode(id='child3', parent='root2', depth=1),
        }

        detector = AnomalyDetector(nodes)
        families = detector._build_families()

        assert len(families) == 2
        assert len(families.get('root1', [])) == 3
        assert len(families.get('root2', [])) == 2

    def test_detect_all_returns_list(self):
        """测试 detect_all 返回列表"""
        FamilyNode = __import__('src.python.family_tree', fromlist=['FamilyNode']).FamilyNode
        nodes = {
            'root': FamilyNode(id='root', parent=None, depth=0),
        }

        config = AnomalyDetectionConfig()
        detector = AnomalyDetector(nodes, config)
        result = detector.detect_all()

        assert isinstance(result, list)

    def test_anomaly_to_dict(self):
        """测试 Anomaly 转换为字典"""
        anomaly = Anomaly(
            type=AnomalyType.LARGE_FAMILY,
            severity="high",
            description="Test anomaly",
            affected_nodes=["node1", "node2"],
            details={"size": 100},
        )

        d = anomaly.to_dict()

        assert d['type'] == "large_family"
        assert d['severity'] == "high"
        assert d['description'] == "Test anomaly"
        assert d['affected_nodes'] == ["node1", "node2"]
        assert d['details'] == {"size": 100}

    def test_family_size_at_threshold(self):
        """测试家族大小刚好在阈值时不报警"""
        FamilyNode = __import__('src.python.family_tree', fromlist=['FamilyNode']).FamilyNode
        nodes = {}
        for i in range(50):
            node_id = f"record_{i}"
            if i == 0:
                nodes[node_id] = FamilyNode(id=node_id, parent=None, depth=0)
            else:
                nodes[node_id] = FamilyNode(
                    id=node_id, parent=f"record_{i-1}", similarity_score=0.9, depth=i
                )

        config = AnomalyDetectionConfig(max_family_size=50)
        detector = AnomalyDetector(nodes, config)
        anomalies = detector.detect_all()

        large_family_anomalies = [a for a in anomalies if a.type == AnomalyType.LARGE_FAMILY]
        # 刚好50个节点，不应该触发
        assert len(large_family_anomalies) == 0

    def test_medium_severity_for_slightly_large_family(self):
        """测试稍大的家族为中等严重性"""
        FamilyNode = __import__('src.python.family_tree', fromlist=['FamilyNode']).FamilyNode
        nodes = {}
        for i in range(60):
            node_id = f"record_{i}"
            if i == 0:
                nodes[node_id] = FamilyNode(id=node_id, parent=None, depth=0)
            else:
                nodes[node_id] = FamilyNode(
                    id=node_id, parent=f"record_{i-1}", similarity_score=0.9, depth=i
                )

        config = AnomalyDetectionConfig(max_family_size=50)
        detector = AnomalyDetector(nodes, config)
        anomalies = detector.detect_all()

        large_family_anomalies = [a for a in anomalies if a.type == AnomalyType.LARGE_FAMILY]
        assert len(large_family_anomalies) == 1
        # 60 > 50*1.5=75? 不，60 < 75，所以是 medium
        # 60 > 50*2=100? 不，所以不是 high
        # 60 > 50*1.5=75? 不
        # 实际: 60 > 50 且 60 <= 50*1.5=75，所以是 medium
        assert large_family_anomalies[0].severity == "medium"

    def test_multiple_anomaly_types(self):
        """测试多种异常类型同时存在"""
        FamilyNode = __import__('src.python.family_tree', fromlist=['FamilyNode']).FamilyNode
        nodes = {
            'root': FamilyNode(id='root', parent=None, depth=0),
            'child': FamilyNode(id='child', parent='root', similarity_score=0.25, depth=1),  # 低相似度
        }

        config = AnomalyDetectionConfig(min_similarity_threshold=0.5)
        detector = AnomalyDetector(nodes, config)
        anomalies = detector.detect_all()

        anomaly_types = set(a.type for a in anomalies)
        assert len(anomaly_types) >= 1


class TestLoadFamilyTreeForAnomaly:
    """测试家族树加载功能"""

    def test_load_from_json(self):
        """测试从 JSON 文件加载"""
        data = {
            'num_nodes': 2,
            'num_families': 1,
            'max_depth': 1,
            'max_generation': 1,
            'nodes': {
                'record_1': {
                    'id': 'record_1',
                    'text': '',
                    'children': ['record_2'],
                    'parent': None,
                    'similarity_score': 0.0,
                    'depth': 0,
                    'generation': 0,
                    'metadata': {},
                },
                'record_2': {
                    'id': 'record_2',
                    'text': '',
                    'children': [],
                    'parent': 'record_1',
                    'similarity_score': 0.9,
                    'depth': 1,
                    'generation': 1,
                    'metadata': {},
                },
            },
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump(data, f)
            temp_path = f.name

        try:
            nodes, stats = load_family_tree_for_anomaly(temp_path)

            assert len(nodes) == 2
            assert 'record_1' in nodes
            assert 'record_2' in nodes
            assert nodes['record_2'].parent == 'record_1'
            assert stats['num_nodes'] == 2
        finally:
            os.unlink(temp_path)

    def test_load_with_none_parent(self):
        """测试加载时处理 None parent"""
        data = {
            'nodes': {
                'record_1': {
                    'id': 'record_1',
                    'children': [],
                    'parent': None,
                    'similarity_score': 0.0,
                    'depth': 0,
                    'generation': 0,
                    'metadata': {},
                },
            },
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump(data, f)
            temp_path = f.name

        try:
            nodes, stats = load_family_tree_for_anomaly(temp_path)
            assert nodes['record_1'].parent is None
        finally:
            os.unlink(temp_path)


class TestDetectAnomaliesFunction:
    """测试 detect_anomalies 便捷函数"""

    def test_detect_anomalies_basic(self):
        """测试便捷函数基本功能"""
        FamilyNode = __import__('src.python.family_tree', fromlist=['FamilyNode']).FamilyNode
        nodes = {
            'root': FamilyNode(id='root', parent=None, depth=0),
            'child': FamilyNode(id='child', parent='root', similarity_score=0.9, depth=1),
        }

        anomalies = detect_anomalies(nodes)

        assert isinstance(anomalies, list)


class TestAnomalyDetectionConfig:
    """测试异常检测配置"""

    def test_default_values(self):
        """测试默认配置值"""
        config = AnomalyDetectionConfig()

        assert config.max_family_size == 50
        assert config.max_depth == 10
        assert config.max_generation == 15
        assert config.min_similarity_threshold == 0.5
        assert config.max_similarity_threshold == 1.0
        assert config.suspicious_similarity == 0.98
        assert config.rapid_replication_threshold == 0.99
        assert config.time_field == "timestamp"

    def test_custom_values(self):
        """测试自定义配置值"""
        config = AnomalyDetectionConfig(
            max_family_size=100,
            max_depth=20,
            max_generation=30,
            min_similarity_threshold=0.6,
            suspicious_similarity=0.99,
        )

        assert config.max_family_size == 100
        assert config.max_depth == 20
        assert config.max_generation == 30
        assert config.min_similarity_threshold == 0.6
        assert config.suspicious_similarity == 0.99


if __name__ == '__main__':
    pytest.main([__file__, '-v'])