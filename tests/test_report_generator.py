"""
报告生成器单元测试
"""

import json
import os
import tempfile
import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src' / 'python'))
from typing import Dict, Any

from report_generator import (
    LineageReportConfig,
    LineageSummary,
    ReportGenerator,
    load_family_tree_json,
    generate_llm_narration,
)


# 测试数据
@pytest.fixture
def sample_nodes() -> Dict[str, Any]:
    """创建测试用家族树节点"""
    return {
        'record_1': {
            'id': 'record_1',
            'text': '这是第一份病历',
            'children': ['record_2', 'record_3'],
            'parent': None,
            'similarity_score': 0.0,
            'depth': 0,
            'generation': 0,
            'metadata': {}
        },
        'record_2': {
            'id': 'record_2',
            'text': '这是第二份病历，复制自第一份',
            'children': ['record_4'],
            'parent': 'record_1',
            'similarity_score': 0.96,
            'depth': 1,
            'generation': 1,
            'metadata': {}
        },
        'record_3': {
            'id': 'record_3',
            'text': '这是第三份病历',
            'children': [],
            'parent': 'record_1',
            'similarity_score': 0.85,
            'depth': 1,
            'generation': 1,
            'metadata': {}
        },
        'record_4': {
            'id': 'record_4',
            'text': '这是第四份病历，复制自第二份',
            'children': [],
            'parent': 'record_2',
            'similarity_score': 0.98,
            'depth': 2,
            'generation': 2,
            'metadata': {}
        },
    }


@pytest.fixture
def sample_stats() -> Dict[str, Any]:
    """创建测试用统计信息"""
    return {
        'num_nodes': 4,
        'num_families': 1,
        'max_depth': 2,
        'max_generation': 2,
        'family_sizes': {'record_1': 4},
        'suspicious_chains': [
            {
                'chain': ['record_1', 'record_2', 'record_4'],
                'length': 3,
                'avg_similarity': 0.97,
                'root_id': 'record_1',
                'leaf_id': 'record_4',
            }
        ]
    }


@pytest.fixture
def family_tree_json_file(sample_nodes, sample_stats, tmp_path):
    """创建临时家族树 JSON 文件"""
    data = {
        'nodes': sample_nodes,
        'num_nodes': sample_stats['num_nodes'],
        'num_families': sample_stats['num_families'],
        'max_depth': sample_stats['max_depth'],
        'max_generation': sample_stats['max_generation'],
    }
    file_path = tmp_path / "family_tree.json"
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f)
    return str(file_path)


class TestLineageSummary:
    """血缘摘要测试"""

    def test_num_records(self, sample_nodes, sample_stats):
        """测试总病历数"""
        from family_tree import FamilyNode
        nodes = {k: FamilyNode.from_dict(v) for k, v in sample_nodes.items()}
        summary = LineageSummary(nodes, sample_stats)
        assert summary.num_records == 4

    def test_num_families(self, sample_nodes, sample_stats):
        """测试家族数量"""
        from family_tree import FamilyNode
        nodes = {k: FamilyNode.from_dict(v) for k, v in sample_nodes.items()}
        summary = LineageSummary(nodes, sample_stats)
        assert summary.num_families == 1

    def test_max_depth(self, sample_nodes, sample_stats):
        """测试最大深度"""
        from family_tree import FamilyNode
        nodes = {k: FamilyNode.from_dict(v) for k, v in sample_nodes.items()}
        summary = LineageSummary(nodes, sample_stats)
        assert summary.max_depth == 2

    def test_max_generation(self, sample_nodes, sample_stats):
        """测试最大代数"""
        from family_tree import FamilyNode
        nodes = {k: FamilyNode.from_dict(v) for k, v in sample_nodes.items()}
        summary = LineageSummary(nodes, sample_stats)
        assert summary.max_generation == 2

    def test_suspicious_chains(self, sample_nodes, sample_stats):
        """测试可疑复制链"""
        from family_tree import FamilyNode
        nodes = {k: FamilyNode.from_dict(v) for k, v in sample_nodes.items()}
        summary = LineageSummary(nodes, sample_stats)
        assert len(summary.suspicious_chains) == 1
        assert summary.suspicious_chains[0]['length'] == 3

    def test_get_family_details(self, sample_nodes, sample_stats):
        """测试获取家族详情"""
        from family_tree import FamilyNode
        nodes = {k: FamilyNode.from_dict(v) for k, v in sample_nodes.items()}
        summary = LineageSummary(nodes, sample_stats)
        families = summary.get_family_details()
        assert len(families) == 1
        assert families[0]['root_id'] == 'record_1'
        assert families[0]['size'] == 4

    def test_get_copy_statistics(self, sample_nodes, sample_stats):
        """测试复制统计"""
        from family_tree import FamilyNode
        nodes = {k: FamilyNode.from_dict(v) for k, v in sample_nodes.items()}
        summary = LineageSummary(nodes, sample_stats)
        stats = summary.get_copy_statistics()
        assert stats['total_records'] == 4
        assert stats['copied_records'] == 3
        assert stats['independent_records'] == 1
        assert stats['copy_ratio'] == 0.75


class TestReportGenerator:
    """报告生成器测试"""

    def test_generate_json_report(self, sample_nodes, sample_stats, tmp_path):
        """测试 JSON 报告生成"""
        from family_tree import FamilyNode
        nodes = {k: FamilyNode.from_dict(v) for k, v in sample_nodes.items()}
        config = LineageReportConfig()
        generator = ReportGenerator(config)

        output_path = tmp_path / "report.json"
        result = generator.generate_json_report(nodes, sample_stats, str(output_path))

        assert os.path.exists(result)
        with open(result, 'r', encoding='utf-8') as f:
            report = json.load(f)

        assert 'report_info' in report
        assert 'summary' in report
        assert report['summary']['total_records'] == 4
        assert report['summary']['num_families'] == 1

    def test_generate_json_report_without_text(self, sample_nodes, sample_stats, tmp_path):
        """测试不包含文本的 JSON 报告"""
        from family_tree import FamilyNode
        nodes = {k: FamilyNode.from_dict(v) for k, v in sample_nodes.items()}
        config = LineageReportConfig(include_text=False)
        generator = ReportGenerator(config)

        output_path = tmp_path / "report.json"
        generator.generate_json_report(nodes, sample_stats, str(output_path))

        with open(output_path, 'r', encoding='utf-8') as f:
            report = json.load(f)

        # 验证不包含文本
        for node_data in report['nodes'].values():
            assert 'text' not in node_data

    def test_generate_json_report_with_text(self, sample_nodes, sample_stats, tmp_path):
        """测试包含文本的 JSON 报告"""
        from family_tree import FamilyNode
        nodes = {k: FamilyNode.from_dict(v) for k, v in sample_nodes.items()}
        config = LineageReportConfig(include_text=True)
        generator = ReportGenerator(config)

        output_path = tmp_path / "report.json"
        generator.generate_json_report(nodes, sample_stats, str(output_path))

        with open(output_path, 'r', encoding='utf-8') as f:
            report = json.load(f)

        # 验证包含文本
        for node_id, node_data in report['nodes'].items():
            assert 'text' in node_data
            assert node_data['text'] == sample_nodes[node_id]['text']

    def test_generate_html_report(self, sample_nodes, sample_stats, tmp_path):
        """测试 HTML 报告生成"""
        from family_tree import FamilyNode
        nodes = {k: FamilyNode.from_dict(v) for k, v in sample_nodes.items()}
        config = LineageReportConfig()
        generator = ReportGenerator(config)

        output_path = tmp_path / "report.html"
        result = generator.generate_html_report(nodes, sample_stats, str(output_path))

        assert os.path.exists(result)
        with open(result, 'r', encoding='utf-8') as f:
            html_content = f.read()

        assert '<html' in html_content
        assert '病历血缘分析报告' in html_content
        assert str(sample_stats['num_nodes']) in html_content

    def test_generate_text_summary(self, sample_nodes, sample_stats):
        """测试文本摘要生成"""
        from family_tree import FamilyNode
        nodes = {k: FamilyNode.from_dict(v) for k, v in sample_nodes.items()}
        config = LineageReportConfig()
        generator = ReportGenerator(config)

        text = generator.generate_text_summary(nodes, sample_stats)

        assert '病历血缘分析报告' in text
        assert '总病历数: 4' in text
        assert '家族数量: 1' in text
        assert '复制比例' in text

    def test_generate_text_summary_contains_suspicious_chains(self, sample_nodes, sample_stats):
        """测试文本摘要包含可疑链"""
        from family_tree import FamilyNode
        nodes = {k: FamilyNode.from_dict(v) for k, v in sample_nodes.items()}
        config = LineageReportConfig()
        generator = ReportGenerator(config)

        text = generator.generate_text_summary(nodes, sample_stats)

        assert '可疑复制链' in text
        assert 'record_1 -> record_2 -> record_4' in text


class TestLoadFamilyTreeJson:
    """加载家族树 JSON 测试"""

    def test_load_family_tree_json(self, family_tree_json_file):
        """测试加载家族树 JSON"""
        nodes, stats = load_family_tree_json(family_tree_json_file)

        assert len(nodes) == 4
        assert 'record_1' in nodes
        assert nodes['record_1'].parent is None
        assert nodes['record_2'].parent == 'record_1'
        assert nodes['record_2'].similarity_score == 0.96

    def test_load_family_tree_json_stats(self, family_tree_json_file):
        """测试加载统计信息"""
        nodes, stats = load_family_tree_json(family_tree_json_file)

        assert stats['num_nodes'] == 4
        assert stats['num_families'] == 1
        assert stats['max_depth'] == 2


class TestGenerateLlmNarration:
    """LLM 叙述生成测试"""

    def test_generate_llm_narration_without_api_key(self, sample_nodes, sample_stats):
        """测试无 API 密钥时返回 None"""
        result = generate_llm_narration(
            {}, sample_stats,
            model='gpt-3.5-turbo',
            api_key=None
        )
        assert result is None

    def test_generate_llm_narration_with_invalid_key(self, sample_nodes, sample_stats):
        """测试使用无效 API 密钥时返回 None"""
        result = generate_llm_narration(
            {}, sample_stats,
            model='gpt-3.5-turbo',
            api_key='invalid-key'
        )
        # 由于没有真实的 API key，应该返回 None
        assert result is None


class TestLineageReportConfig:
    """报告配置测试"""

    def test_default_config(self):
        """测试默认配置"""
        config = LineageReportConfig()
        assert config.include_text is False
        assert config.include_llm_narration is False
        assert config.suspicious_threshold == 0.95
        assert config.max_chain_display == 10

    def test_custom_config(self):
        """测试自定义配置"""
        config = LineageReportConfig(
            include_text=True,
            include_llm_narration=True,
            suspicious_threshold=0.90,
            max_chain_display=20
        )
        assert config.include_text is True
        assert config.include_llm_narration is True
        assert config.suspicious_threshold == 0.90
        assert config.max_chain_display == 20


if __name__ == '__main__':
    pytest.main([__file__, '-v'])