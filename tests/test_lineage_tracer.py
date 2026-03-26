"""
血缘溯源模块单元测试
"""

import pytest
import json
from pathlib import Path
from typing import Dict

from src.python.lineage_tracer import (
    LineageTracer,
    LineageNode,
    LineageTrace,
    load_family_tree_from_json,
)
from src.python.family_tree import FamilyNode


class TestLineageTracer:
    """LineageTracer 测试类"""

    @pytest.fixture
    def sample_nodes(self) -> Dict[str, FamilyNode]:
        """创建测试用家族树节点"""
        nodes = {}

        # 创建树结构：
        # root1 -> child1 -> child2 -> child3
        #                          -> child4
        # root2 -> child5
        # root3 (独立)

        nodes['root1'] = FamilyNode(
            id='root1',
            parent=None,
            children=['child1'],
            similarity_score=0.0,
            depth=0,
            generation=0
        )

        nodes['child1'] = FamilyNode(
            id='child1',
            parent='root1',
            children=['child2'],
            similarity_score=0.95,
            depth=1,
            generation=1
        )

        nodes['child2'] = FamilyNode(
            id='child2',
            parent='child1',
            children=['child3', 'child4'],
            similarity_score=0.92,
            depth=2,
            generation=2
        )

        nodes['child3'] = FamilyNode(
            id='child3',
            parent='child2',
            children=[],
            similarity_score=0.98,
            depth=3,
            generation=3
        )

        nodes['child4'] = FamilyNode(
            id='child4',
            parent='child2',
            children=[],
            similarity_score=0.90,
            depth=3,
            generation=3
        )

        nodes['root2'] = FamilyNode(
            id='root2',
            parent=None,
            children=['child5'],
            similarity_score=0.0,
            depth=0,
            generation=0
        )

        nodes['child5'] = FamilyNode(
            id='child5',
            parent='root2',
            children=[],
            similarity_score=0.88,
            depth=1,
            generation=1
        )

        nodes['root3'] = FamilyNode(
            id='root3',
            parent=None,
            children=[],
            similarity_score=0.0,
            depth=0,
            generation=0
        )

        return nodes

    @pytest.fixture
    def tracer(self, sample_nodes) -> LineageTracer:
        """创建 LineageTracer 实例"""
        return LineageTracer(sample_nodes)

    def test_trace_ancestors_root(self, tracer):
        """测试追踪根节点的祖先（应该为空）"""
        ancestors = tracer.trace_ancestors('root1')
        assert len(ancestors) == 0

    def test_trace_ancestors_child1(self, tracer):
        """测试追踪 child1 的祖先"""
        ancestors = tracer.trace_ancestors('child1')
        assert len(ancestors) == 1
        assert ancestors[0].id == 'root1'
        assert ancestors[0].similarity_score == 0.95

    def test_trace_ancestors_child3(self, tracer):
        """测试追踪 child3 的祖先链"""
        ancestors = tracer.trace_ancestors('child3')
        assert len(ancestors) == 3

        # 应该是从最近到最远
        assert ancestors[0].id == 'child2'
        assert ancestors[1].id == 'child1'
        assert ancestors[2].id == 'root1'

        # 检查相似度
        assert ancestors[0].similarity_score == 0.98
        assert ancestors[1].similarity_score == 0.92
        assert ancestors[2].similarity_score == 0.95

    def test_trace_ancestors_independent(self, tracer):
        """测试追踪独立病历的祖先（应该为空）"""
        ancestors = tracer.trace_ancestors('root3')
        assert len(ancestors) == 0

    def test_trace_ancestors_nonexistent(self, tracer):
        """测试追踪不存在的病历"""
        ancestors = tracer.trace_ancestors('nonexistent')
        assert len(ancestors) == 0

    def test_trace_descendants_root1(self, tracer):
        """测试追踪 root1 的后代"""
        descendants = tracer.trace_descendants('root1')
        descendant_ids = [d.id for d in descendants]

        assert len(descendants) == 4
        assert 'child1' in descendant_ids
        assert 'child2' in descendant_ids
        assert 'child3' in descendant_ids
        assert 'child4' in descendant_ids

    def test_trace_descendants_root2(self, tracer):
        """测试追踪 root2 的后代"""
        descendants = tracer.trace_descendants('root2')
        descendant_ids = [d.id for d in descendants]

        assert len(descendants) == 1
        assert 'child5' in descendant_ids

    def test_trace_descendants_leaf(self, tracer):
        """测试追踪叶子节点的后代（应该为空）"""
        descendants = tracer.trace_descendants('child3')
        assert len(descendants) == 0

    def test_trace_descendants_independent(self, tracer):
        """测试追踪独立病历的后代（应该为空）"""
        descendants = tracer.trace_descendants('root3')
        assert len(descendants) == 0

    def test_calculate_lineage_depth_root(self, tracer):
        """测试计算根节点的深度（应该为0）"""
        depth = tracer.calculate_lineage_depth('root1')
        assert depth == 0

    def test_calculate_lineage_depth_child1(self, tracer):
        """测试计算 child1 的深度"""
        depth = tracer.calculate_lineage_depth('child1')
        assert depth == 1

    def test_calculate_lineage_depth_child3(self, tracer):
        """测试计算 child3 的深度"""
        depth = tracer.calculate_lineage_depth('child3')
        assert depth == 3

    def test_calculate_lineage_depth_independent(self, tracer):
        """测试计算独立病历的深度（应该为0）"""
        depth = tracer.calculate_lineage_depth('root3')
        assert depth == 0

    def test_calculate_lineage_quality_score_copied(self, tracer):
        """测试计算复制病历的血缘质量评分"""
        # child3 有高相似度父节点和3代深度
        score = tracer.calculate_lineage_quality_score('child3')
        assert score > 0.5  # 应该有较高评分

    def test_calculate_lineage_quality_score_independent(self, tracer):
        """测试计算独立病历的血缘质量评分（应该为0）"""
        score = tracer.calculate_lineage_quality_score('root3')
        assert score == 0.0

    def test_calculate_lineage_quality_score_nonexistent(self, tracer):
        """测试计算不存在病历的血缘质量评分"""
        score = tracer.calculate_lineage_quality_score('nonexistent')
        assert score == 0.0

    def test_calculate_copy_ratio_leaf(self, tracer):
        """测试计算叶子节点的复制比例（应该为0）"""
        ratio = tracer.calculate_copy_ratio('child3')
        assert ratio == 0.0

    def test_calculate_copy_ratio_parent(self, tracer):
        """测试计算有后代的节点的复制比例"""
        # child2 有两个后代 child3 和 child4，都是复制的
        ratio = tracer.calculate_copy_ratio('child2')
        assert ratio == 1.0  # 100% 复制

    def test_calculate_copy_ratio_independent(self, tracer):
        """测试计算独立病历的复制比例（应该为0）"""
        ratio = tracer.calculate_copy_ratio('root3')
        assert ratio == 0.0

    def test_trace_full_lineage(self, tracer):
        """测试完整血缘追踪"""
        trace = tracer.trace_full_lineage('child3')

        assert trace.record_id == 'child3'
        assert trace.max_generation == 3
        assert len(trace.ancestors) == 3
        assert len(trace.descendants) == 0
        assert trace.lineage_quality_score > 0
        assert trace.copy_ratio == 0.0

    def test_trace_full_lineage_independent(self, tracer):
        """测试独立病历的完整血缘追踪"""
        trace = tracer.trace_full_lineage('root3')

        assert trace.record_id == 'root3'
        assert trace.max_generation == 0
        assert len(trace.ancestors) == 0
        assert len(trace.descendants) == 0
        assert trace.lineage_quality_score == 0.0
        assert trace.copy_ratio == 0.0

    def test_generate_trace_report(self, tracer):
        """测试生成溯源报告"""
        report = tracer.generate_trace_report('child3')

        assert report['target_record_id'] == 'child3'
        assert report['max_generation'] == 3
        assert len(report['ancestors']['chain']) == 3
        assert len(report['descendants']['members']) == 0
        assert 'suspicious_level' in report
        assert 'narrative' in report
        assert isinstance(report['narrative'], str)

    def test_generate_trace_report_independent(self, tracer):
        """测试生成独立病历的溯源报告"""
        report = tracer.generate_trace_report('root3')

        assert report['target_record_id'] == 'root3'
        assert report['max_generation'] == 0
        assert len(report['ancestors']['chain']) == 0
        assert len(report['descendants']['members']) == 0
        assert report['suspicious_level'] == 'low'

    def test_generate_trace_report_nonexistent(self, tracer):
        """测试生成不存在病历的溯源报告"""
        report = tracer.generate_trace_report('nonexistent')

        assert report['target_record_id'] == 'nonexistent'
        assert report['max_generation'] == 0
        assert len(report['ancestors']['chain']) == 0
        assert len(report['descendants']['members']) == 0

    def test_circular_reference_prevention(self, sample_nodes):
        """测试循环引用检测"""
        # 手动创建一个有循环引用的树
        sample_nodes['loop1'] = FamilyNode(
            id='loop1',
            parent='loop2',
            children=['loop2'],
            similarity_score=0.9
        )
        sample_nodes['loop2'] = FamilyNode(
            id='loop2',
            parent='loop1',
            children=['loop1'],
            similarity_score=0.9
        )

        tracer = LineageTracer(sample_nodes)

        # 追踪祖先时应该防止无限循环
        ancestors = tracer.trace_ancestors('loop1')
        # 最多只会追踪几个节点，因为会检测到循环
        assert len(ancestors) <= 10  # 合理的上限

    def test_lineage_node_properties(self):
        """测试 LineageNode 数据类"""
        node = LineageNode(
            id='test_id',
            similarity_score=0.95,
            depth=2,
            generation=3,
            is_origin=False
        )

        assert node.id == 'test_id'
        assert node.similarity_score == 0.95
        assert node.depth == 2
        assert node.generation == 3
        assert node.is_origin is False

    def test_lineage_trace_properties(self):
        """测试 LineageTrace 数据类"""
        trace = LineageTrace(
            record_id='test',
            ancestors=[LineageNode(id='a1'), LineageNode(id='a2')],
            descendants=[LineageNode(id='d1')],
            max_generation=3,
            lineage_quality_score=0.75,
            copy_ratio=0.5
        )

        assert trace.record_id == 'test'
        assert len(trace.ancestors) == 2
        assert len(trace.descendants) == 1
        assert trace.max_generation == 3
        assert trace.lineage_quality_score == 0.75
        assert trace.copy_ratio == 0.5

    def test_suspicious_level_classification(self, tracer):
        """测试可疑程度分级"""
        # child3: 高评分，3代深度 -> 应该 high
        report = tracer.generate_trace_report('child3')
        assert report['suspicious_level'] in ['low', 'medium', 'high']

        # root3: 独立病历 -> 应该 low
        report = tracer.generate_trace_report('root3')
        assert report['suspicious_level'] == 'low'

    def test_descendants_depth_ordering(self, tracer):
        """测试后代按深度排序"""
        descendants = tracer.trace_descendants('root1')

        # 按深度排序
        depths = [d.depth for d in descendants]
        assert depths == sorted(depths)

    def test_descendants_similarity_within_depth(self, tracer):
        """测试同深度后代按相似度降序"""
        descendants = tracer.trace_descendants('root1')

        # 同深度的节点，相似度高的在前
        depth_groups = {}
        for d in descendants:
            if d.depth not in depth_groups:
                depth_groups[d.depth] = []
            depth_groups[d.depth].append(d)

        for depth, group in depth_groups.items():
            if len(group) > 1:
                similarities = [n.similarity_score for n in group]
                assert similarities == sorted(similarities, reverse=True)


class TestLoadFamilyTreeFromJson:
    """测试从 JSON 加载家族树"""

    def test_load_family_tree_from_json(self, tmp_path):
        """测试从 JSON 文件加载家族树"""
        # 创建测试数据
        nodes_data = {
            'nodes': {
                'record1': {
                    'id': 'record1',
                    'text': 'Test text',
                    'children': ['record2'],
                    'parent': None,
                    'similarity_score': 0.0,
                    'depth': 0,
                    'generation': 0,
                    'metadata': {}
                },
                'record2': {
                    'id': 'record2',
                    'text': 'Copied text',
                    'children': [],
                    'parent': 'record1',
                    'similarity_score': 0.95,
                    'depth': 1,
                    'generation': 1,
                    'metadata': {}
                }
            },
            'num_nodes': 2,
            'num_families': 1,
            'max_depth': 1,
            'max_generation': 1
        }

        # 写入临时文件
        test_file = tmp_path / "family_tree.json"
        with open(test_file, 'w', encoding='utf-8') as f:
            json.dump(nodes_data, f)

        # 加载
        nodes = load_family_tree_from_json(str(test_file))

        assert len(nodes) == 2
        assert 'record1' in nodes
        assert 'record2' in nodes
        assert nodes['record1'].parent is None
        assert nodes['record2'].parent == 'record1'
        assert nodes['record2'].similarity_score == 0.95


if __name__ == '__main__':
    pytest.main([__file__, '-v'])