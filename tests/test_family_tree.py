"""
家族树构建模块单元测试
"""

import pytest
import numpy as np
import json
import pickle
import tempfile
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'src' / 'python'))

from family_tree import (
    FamilyNode,
    HierarchicalClustering,
    GreedyTreeBuilder,
    MinimumSpanningTree,
    TreeBuilderFactory,
    build_family_tree,
    save_family_tree,
    get_tree_statistics,
    load_similarity_matrix,
    _is_descendant,
    _trace_chain,
    detect_merge_points,
    calculate_multi_level_lineage,
    calculate_lineage_dilution,
    update_tree_with_multi_level_features,
)


class TestFamilyNode:
    """FamilyNode 单元测试"""

    def test_create_node(self):
        """测试创建节点"""
        node = FamilyNode(id="record_1", text="病历内容", similarity_score=0.95)
        assert node.id == "record_1"
        assert node.text == "病历内容"
        assert node.similarity_score == 0.95
        assert node.children == []
        assert node.parent is None
        assert node.depth == 0
        assert node.generation == 0

    def test_to_dict(self):
        """测试转换为字典"""
        node = FamilyNode(id="record_1", similarity_score=0.95, depth=2, generation=1)
        node_dict = node.to_dict()
        assert node_dict['id'] == "record_1"
        assert node_dict['similarity_score'] == 0.95
        assert node_dict['depth'] == 2
        assert node_dict['generation'] == 1

    def test_from_dict(self):
        """测试从字典创建"""
        data = {
            'id': 'record_1',
            'text': '内容',
            'children': ['record_2', 'record_3'],
            'parent': None,
            'similarity_score': 0.9,
            'depth': 1,
            'generation': 0,
            'metadata': {}
        }
        node = FamilyNode.from_dict(data)
        assert node.id == 'record_1'
        assert node.text == '内容'
        assert node.children == ['record_2', 'record_3']
        assert node.parent is None
        assert node.similarity_score == 0.9


class TestHierarchicalClustering:
    """HierarchicalClustering 测试"""

    def test_build_simple_tree(self):
        """测试简单树构建"""
        # 创建4个病历的相似度矩阵
        # r1 和 r2 高度相似，r3 和 r4 高度相似
        matrix = np.array([
            [1.0, 0.95, 0.3, 0.2],
            [0.95, 1.0, 0.25, 0.22],
            [0.3, 0.25, 1.0, 0.92],
            [0.2, 0.22, 0.92, 1.0],
        ])
        record_ids = ['r1', 'r2', 'r3', 'r4']

        builder = HierarchicalClustering(threshold=0.8)
        nodes = builder.build(matrix, record_ids)

        assert len(nodes) == 4

        # 验证 r1 和 r2 应该有父子关系（相似度 0.95 > 0.8）
        # 或验证 r3 和 r4 应该有父子关系（相似度 0.92 > 0.8）
        has_r1_r2_relation = nodes['r1'].parent == 'r2' or nodes['r2'].parent == 'r1'
        has_r3_r4_relation = nodes['r3'].parent == 'r4' or nodes['r4'].parent == 'r3'

        assert has_r1_r2_relation or has_r3_r4_relation, \
            f"Expected r1-r2 or r3-r4 relationship. r1.parent={nodes['r1'].parent}, r2.parent={nodes['r2'].parent}, r3.parent={nodes['r3'].parent}, r4.parent={nodes['r4'].parent}"

    def test_build_no_similarity(self):
        """测试没有高相似度的情况"""
        matrix = np.array([
            [1.0, 0.3, 0.2],
            [0.3, 1.0, 0.25],
            [0.2, 0.25, 1.0],
        ])
        record_ids = ['r1', 'r2', 'r3']

        builder = HierarchicalClustering(threshold=0.8)
        nodes = builder.build(matrix, record_ids)

        assert len(nodes) == 3
        # 所有节点都应该是根节点
        roots = [n for n in nodes.values() if n.parent is None]
        assert len(roots) == 3

    def test_threshold_zero(self):
        """测试阈值为0的情况"""
        matrix = np.array([
            [1.0, 0.5, 0.3],
            [0.5, 1.0, 0.4],
            [0.3, 0.4, 1.0],
        ])
        record_ids = ['r1', 'r2', 'r3']

        builder = HierarchicalClustering(threshold=0.0)
        nodes = builder.build(matrix, record_ids)

        # 应该有父子关系
        parents = [n for n in nodes.values() if n.parent is not None]
        assert len(parents) > 0


class TestGreedyTreeBuilder:
    """GreedyTreeBuilder 测试"""

    def test_build_simple_tree(self):
        """测试简单树构建"""
        matrix = np.array([
            [1.0, 0.95, 0.3, 0.2],
            [0.95, 1.0, 0.25, 0.22],
            [0.3, 0.25, 1.0, 0.92],
            [0.2, 0.22, 0.92, 1.0],
        ])
        record_ids = ['r1', 'r2', 'r3', 'r4']

        builder = GreedyTreeBuilder(threshold=0.8)
        nodes = builder.build(matrix, record_ids)

        assert len(nodes) == 4

        # 应该有根节点（贪心算法选择平均相似度最高的作为根）
        roots = [n for n in nodes.values() if n.parent is None]
        assert len(roots) >= 1

        # 验证 r3 和 r4 应该有父子关系（相似度 0.92 > 0.8）
        r3 = nodes['r3']
        r4 = nodes['r4']
        assert r3.parent == r4.id or r4.parent == r3.id or (
            # 或 r3 是根且 r4 是其子节点
            r3.parent is None and r4.parent == r3.id
        )

    def test_all_similar_records(self):
        """测试所有记录都相似的情况"""
        matrix = np.array([
            [1.0, 0.95, 0.92],
            [0.95, 1.0, 0.93],
            [0.92, 0.93, 1.0],
        ])
        record_ids = ['r1', 'r2', 'r3']

        builder = GreedyTreeBuilder(threshold=0.8)
        nodes = builder.build(matrix, record_ids)

        assert len(nodes) == 3
        # 应该有父子关系
        children = [n for n in nodes.values() if n.parent is not None]
        assert len(children) == 2

    def test_no_similarity_threshold_high(self):
        """测试高阈值下没有相似对"""
        matrix = np.array([
            [1.0, 0.5, 0.3],
            [0.5, 1.0, 0.4],
            [0.3, 0.4, 1.0],
        ])
        record_ids = ['r1', 'r2', 'r3']

        builder = GreedyTreeBuilder(threshold=0.99)
        nodes = builder.build(matrix, record_ids)

        # 每个节点可能成为独立根
        assert len(nodes) == 3


class TestMinimumSpanningTree:
    """MinimumSpanningTree 测试"""

    def test_build_simple_tree(self):
        """测试简单树构建"""
        matrix = np.array([
            [1.0, 0.95, 0.3, 0.2],
            [0.95, 1.0, 0.25, 0.22],
            [0.3, 0.25, 1.0, 0.92],
            [0.2, 0.22, 0.92, 1.0],
        ])
        record_ids = ['r1', 'r2', 'r3', 'r4']

        builder = MinimumSpanningTree(threshold=0.0)
        nodes = builder.build(matrix, record_ids)

        assert len(nodes) == 4

        # MST应该连接所有节点
        roots = [n for n in nodes.values() if n.parent is None]
        assert len(roots) == 1

    def test_threshold_filtering(self):
        """测试阈值过滤"""
        matrix = np.array([
            [1.0, 0.95, 0.1],
            [0.95, 1.0, 0.12],
            [0.1, 0.12, 1.0],
        ])
        record_ids = ['r1', 'r2', 'r3']

        # 高阈值，应该产生多个根
        builder = MinimumSpanningTree(threshold=0.9)
        nodes = builder.build(matrix, record_ids)

        # 检查是否至少有部分连接
        roots = [n for n in nodes.values() if n.parent is None]
        assert len(roots) >= 1


class TestTreeBuilderFactory:
    """TreeBuilderFactory 测试"""

    def test_create_hierarchical(self):
        """测试创建层次聚类构建器"""
        builder = TreeBuilderFactory.create('hierarchical', threshold=0.8)
        assert isinstance(builder, HierarchicalClustering)

    def test_create_greedy(self):
        """测试创建贪心构建器"""
        builder = TreeBuilderFactory.create('greedy', threshold=0.8)
        assert isinstance(builder, GreedyTreeBuilder)

    def test_create_mst(self):
        """测试创建MST构建器"""
        builder = TreeBuilderFactory.create('mst', threshold=0.8)
        assert isinstance(builder, MinimumSpanningTree)

    def test_invalid_method(self):
        """测试无效方法"""
        with pytest.raises(ValueError) as excinfo:
            TreeBuilderFactory.create('invalid_method')
        assert 'Unknown tree building method' in str(excinfo.value)

    def test_available_methods(self):
        """测试可用方法列表"""
        methods = TreeBuilderFactory.available_methods()
        assert 'hierarchical' in methods
        assert 'greedy' in methods
        assert 'mst' in methods


class TestBuildFamilyTree:
    """build_family_tree 函数测试"""

    def test_build_with_greedy(self):
        """测试使用贪心算法构建"""
        matrix = np.array([
            [1.0, 0.95, 0.3],
            [0.95, 1.0, 0.25],
            [0.3, 0.25, 1.0],
        ])
        record_ids = ['r1', 'r2', 'r3']

        nodes = build_family_tree(matrix, record_ids, method='greedy', threshold=0.8)
        assert len(nodes) == 3

    def test_build_with_hierarchical(self):
        """测试使用层次聚类构建"""
        matrix = np.array([
            [1.0, 0.95, 0.3],
            [0.95, 1.0, 0.25],
            [0.3, 0.25, 1.0],
        ])
        record_ids = ['r1', 'r2', 'r3']

        nodes = build_family_tree(matrix, record_ids, method='hierarchical', threshold=0.8)
        assert len(nodes) == 3


class TestSaveFamilyTree:
    """save_family_tree 函数测试"""

    def test_save_and_load(self):
        """测试保存和加载"""
        nodes = {
            'r1': FamilyNode(id='r1', depth=0, generation=0),
            'r2': FamilyNode(id='r2', parent='r1', similarity_score=0.95, depth=1, generation=1),
        }
        nodes['r1'].children.append('r2')

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            output_path = f.name

        try:
            result = save_family_tree(nodes, output_path)

            assert result['num_nodes'] == 2
            assert result['num_families'] == 1
            assert result['max_depth'] == 1

            # 验证文件内容
            with open(output_path, 'r', encoding='utf-8') as f:
                loaded = json.load(f)
                assert loaded['num_nodes'] == 2
                assert 'r1' in loaded['nodes']
        finally:
            Path(output_path).unlink()


class TestGetTreeStatistics:
    """get_tree_statistics 函数测试"""

    def test_statistics_single_family(self):
        """测试单家族统计"""
        nodes = {
            'r1': FamilyNode(id='r1', depth=0, generation=0),
            'r2': FamilyNode(id='r2', parent='r1', similarity_score=0.95, depth=1, generation=1),
            'r3': FamilyNode(id='r3', parent='r2', similarity_score=0.93, depth=2, generation=2),
        }
        nodes['r1'].children.extend(['r2'])
        nodes['r2'].children.extend(['r3'])

        stats = get_tree_statistics(nodes)

        assert stats['num_nodes'] == 3
        assert stats['num_families'] == 1
        assert stats['max_depth'] == 2
        assert stats['max_generation'] == 2

    def test_statistics_multiple_families(self):
        """测试多家族统计"""
        nodes = {
            'r1': FamilyNode(id='r1', depth=0, generation=0),
            'r2': FamilyNode(id='r2', depth=0, generation=1),
            'r3': FamilyNode(id='r3', depth=0, generation=2),
        }

        stats = get_tree_statistics(nodes)

        assert stats['num_nodes'] == 3
        assert stats['num_families'] == 3
        assert stats['max_depth'] == 0

    def test_suspicious_chain_detection(self):
        """测试可疑链检测"""
        nodes = {
            'r1': FamilyNode(id='r1', depth=0, generation=0),
            'r2': FamilyNode(id='r2', parent='r1', similarity_score=0.98, depth=1, generation=1),
            'r3': FamilyNode(id='r3', parent='r2', similarity_score=0.97, depth=2, generation=2),
            'r4': FamilyNode(id='r4', parent='r3', similarity_score=0.96, depth=3, generation=3),
        }
        nodes['r1'].children.extend(['r2'])
        nodes['r2'].children.extend(['r3'])
        nodes['r3'].children.extend(['r4'])

        stats = get_tree_statistics(nodes)

        assert len(stats['suspicious_chains']) > 0
        # chain length is number of edges (nodes - 1), so chain ['r1','r2','r3','r4'] has length 3
        assert stats['suspicious_chains'][0]['length'] == 3


class TestHelperFunctions:
    """辅助函数测试"""

    def test_is_descendant(self):
        """测试后代检查"""
        nodes = {
            'r1': FamilyNode(id='r1'),
            'r2': FamilyNode(id='r2', parent='r1'),
            'r3': FamilyNode(id='r3', parent='r2'),
        }

        assert _is_descendant(nodes, 'r2', 'r1') == True
        assert _is_descendant(nodes, 'r3', 'r1') == True
        assert _is_descendant(nodes, 'r1', 'r2') == False
        assert _is_descendant(nodes, 'r3', 'r2') == True

    def test_trace_chain(self):
        """测试链追踪"""
        nodes = {
            'r1': FamilyNode(id='r1'),
            'r2': FamilyNode(id='r2', parent='r1'),
            'r3': FamilyNode(id='r3', parent='r2'),
        }

        chain = _trace_chain(nodes, 'r3')
        assert chain == ['r1', 'r2', 'r3']

        chain = _trace_chain(nodes, 'r1')
        assert chain == ['r1']


class TestMultiParentSupport:
    """多父节点支持测试"""

    def test_family_node_add_parent(self):
        """测试添加多父节点"""
        node = FamilyNode(id='r1', text='病历内容')
        assert node.parents == []
        assert node.parent is None

        node.add_parent('parent1', 0.95)
        assert 'parent1' in node.parents
        assert node.parent == 'parent1'
        assert node.similarity_score == 0.95

        # 添加更高相似度的父节点
        node.add_parent('parent2', 0.98)
        assert 'parent2' in node.parents
        assert node.parent == 'parent2'  # 更新为相似度更高的
        assert node.similarity_score == 0.98

    def test_family_node_get_all_parents(self):
        """测试获取所有父节点"""
        node = FamilyNode(id='r1')
        assert node.get_all_parents() == []

        node.add_parent('parent1', 0.90)
        node.add_parent('parent2', 0.85)
        assert len(node.get_all_parents()) == 2

    def test_family_node_to_dict_with_parents(self):
        """测试转换为字典（包含多父节点）"""
        node = FamilyNode(id='r1', parents=['p1', 'p2'], dilution_score=0.8, is_merge_point=True)
        node_dict = node.to_dict()
        assert node_dict['parents'] == ['p1', 'p2']
        assert node_dict['dilution_score'] == 0.8
        assert node_dict['is_merge_point'] == True

    def test_family_node_from_dict_with_parents(self):
        """测试从字典创建（包含多父节点）"""
        data = {
            'id': 'r1',
            'text': '内容',
            'children': [],
            'parent': 'p1',
            'parents': ['p1', 'p2'],
            'similarity_score': 0.9,
            'depth': 1,
            'generation': 1,
            'metadata': {},
            'dilution_score': 0.85,
            'is_merge_point': True
        }
        node = FamilyNode.from_dict(data)
        assert node.parents == ['p1', 'p2']
        assert node.dilution_score == 0.85
        assert node.is_merge_point == True


class TestDetectMergePoints:
    """血缘合并点检测测试"""

    def test_detect_merge_points(self):
        """测试合并点检测"""
        nodes = {
            'r1': FamilyNode(id='r1', generation=0),
            'r2': FamilyNode(id='r2', generation=0),
            'r3': FamilyNode(id='r3', generation=1),
        }
        nodes['r3'].add_parent('r1', 0.95)
        nodes['r3'].add_parent('r2', 0.90)

        merge_points = detect_merge_points(nodes)

        assert len(merge_points) == 1
        assert merge_points[0]['node_id'] == 'r3'
        assert 'r1' in merge_points[0]['parents']
        assert 'r2' in merge_points[0]['parents']
        assert nodes['r3'].is_merge_point == True

    def test_no_merge_points(self):
        """测试无合并点的情况"""
        nodes = {
            'r1': FamilyNode(id='r1', generation=0),
            'r2': FamilyNode(id='r2', parent='r1', generation=1),
            'r3': FamilyNode(id='r3', parent='r2', generation=2),
        }

        merge_points = detect_merge_points(nodes)
        assert len(merge_points) == 0


class TestMultiLevelLineage:
    """多层级血缘路径计算测试"""

    def test_calculate_multi_level_lineage(self):
        """测试多层级血缘计算"""
        nodes = {
            'r1': FamilyNode(id='r1', generation=0, dilution_score=1.0),
            'r2': FamilyNode(id='r2', generation=1),
            'r3': FamilyNode(id='r3', generation=2),
        }
        nodes['r2'].add_parent('r1', 0.95)
        nodes['r3'].add_parent('r2', 0.92)

        lineage = calculate_multi_level_lineage(nodes, 'r3')

        assert lineage['node_id'] == 'r3'
        assert lineage['num_parents'] == 1
        assert lineage['max_ancestor_depth'] == 2
        # dilution_score comes from the node itself
        assert lineage['dilution_score'] == nodes['r3'].dilution_score

    def test_multi_parent_lineage(self):
        """测试多父节点的血缘计算"""
        nodes = {
            'r1': FamilyNode(id='r1', generation=0),
            'r2': FamilyNode(id='r2', generation=0),
            'r3': FamilyNode(id='r3', generation=1),
        }
        nodes['r3'].add_parent('r1', 0.95)
        nodes['r3'].add_parent('r2', 0.88)

        # 先检测合并点
        detect_merge_points(nodes)

        lineage = calculate_multi_level_lineage(nodes, 'r3')

        assert lineage['num_parents'] == 2
        assert 'r1' in lineage['parents']
        assert 'r2' in lineage['parents']
        assert lineage['is_merge_point'] == True


class TestLineageDilution:
    """血缘稀释度计算测试"""

    def test_calculate_lineage_dilution(self):
        """测试稀释度计算"""
        nodes = {
            'r1': FamilyNode(id='r1', generation=0, dilution_score=1.0),
            'r2': FamilyNode(id='r2', generation=1, dilution_score=0.95),
            'r3': FamilyNode(id='r3', generation=2, dilution_score=0.90),
        }
        nodes['r2'].add_parent('r1', 0.95)
        nodes['r3'].add_parent('r2', 0.95)

        dilution = calculate_lineage_dilution(nodes, 'r3', decay_rate=0.05)

        assert dilution['node_id'] == 'r3'
        assert dilution['generation'] == 2
        assert dilution['dilution_rate'] == 0.05
        # 理论稀释度 = (1 - 0.05)^2 = 0.9025
        assert abs(dilution['theoretical_dilution'] - 0.9025) < 0.001

    def test_generation_dilution_stats(self):
        """测试各代稀释度统计"""
        nodes = {
            'r1': FamilyNode(id='r1', generation=0, dilution_score=1.0),
            'r2': FamilyNode(id='r2', generation=1, dilution_score=0.95),
            'r3': FamilyNode(id='r3', generation=1, dilution_score=0.90),
        }

        dilution = calculate_lineage_dilution(nodes, 'r2', decay_rate=0.05)

        assert 0 in dilution['generation_dilution_stats']
        assert 1 in dilution['generation_dilution_stats']
        assert dilution['generation_dilution_stats'][0]['count'] == 1
        assert dilution['generation_dilution_stats'][1]['count'] == 2


class TestUpdateTreeWithMultiLevelFeatures:
    """更新树的多层级特征测试"""

    def test_update_tree_detects_merge_points(self):
        """测试更新树时检测合并点"""
        nodes = {
            'r1': FamilyNode(id='r1', generation=0),
            'r2': FamilyNode(id='r2', generation=0),
            'r3': FamilyNode(id='r3', generation=1),
        }
        nodes['r3'].add_parent('r1', 0.95)
        nodes['r3'].add_parent('r2', 0.90)

        updated = update_tree_with_multi_level_features(nodes)

        assert updated['r3'].is_merge_point == True

    def test_update_tree_calculates_dilution(self):
        """测试更新树时计算稀释度"""
        nodes = {
            'r1': FamilyNode(id='r1', generation=0, dilution_score=1.0),
            'r2': FamilyNode(id='r2', generation=1),
        }
        nodes['r2'].add_parent('r1', 0.95)

        updated = update_tree_with_multi_level_features(nodes, decay_rate=0.05)

        # 稀释度应该 = (1 - 0.05)^1 = 0.95
        assert abs(updated['r2'].dilution_score - 0.95) < 0.001


class TestTreeStatisticsWithMultiLevel:
    """包含多层级血缘的统计信息测试"""

    def test_statistics_include_merge_points(self):
        """测试统计信息包含合并点"""
        nodes = {
            'r1': FamilyNode(id='r1', generation=0),
            'r2': FamilyNode(id='r2', generation=0),
            'r3': FamilyNode(id='r3', generation=1),
        }
        nodes['r3'].add_parent('r1', 0.95)
        nodes['r3'].add_parent('r2', 0.90)

        stats = get_tree_statistics(nodes)

        assert stats['multi_level_stats']['nodes_with_multiple_parents'] == 1
        assert stats['multi_level_stats']['total_merge_points'] == 1
        assert len(stats['merge_points']) == 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])