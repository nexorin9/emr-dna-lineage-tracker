"""
病历血缘报告生成模块
生成血缘分析报告，支持 JSON 和 HTML 格式
"""

import json
import os
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime

from jinja2 import Environment, FileSystemLoader, select_autoescape

try:
    from .family_tree import FamilyNode, load_similarity_matrix, build_family_tree, save_family_tree, get_tree_statistics
    from .lineage_tracer import LineageTracer, load_family_tree_from_json
    from .anomaly_detector import AnomalyDetector, AnomalyDetectionConfig
except ImportError:
    from family_tree import FamilyNode, load_similarity_matrix, build_family_tree, save_family_tree, get_tree_statistics
    from lineage_tracer import LineageTracer, load_family_tree_from_json
    from anomaly_detector import AnomalyDetector, AnomalyDetectionConfig


@dataclass
class LineageReportConfig:
    """报告配置"""
    include_text: bool = False  # 是否在报告中包含病历文本（可能很长）
    include_llm_narration: bool = False  # 是否包含 LLM 生成的血缘叙述
    llm_model: str = "gpt-3.5-turbo"
    openai_api_key: Optional[str] = None
    suspicious_threshold: float = 0.95  # 可疑复制链的相似度阈值
    max_chain_display: int = 10  # 显示的最大链长度


class LineageSummary:
    """血缘摘要"""

    def __init__(self, nodes: Dict[str, FamilyNode], stats: Dict[str, Any]):
        self.nodes = nodes
        self.stats = stats

    @property
    def num_records(self) -> int:
        """总病历数"""
        return self.stats.get('num_nodes', len(self.nodes))

    @property
    def num_families(self) -> int:
        """家族数量"""
        return self.stats.get('num_families', 0)

    @property
    def max_depth(self) -> int:
        """最大深度"""
        return self.stats.get('max_depth', 0)

    @property
    def max_generation(self) -> int:
        """最大代数"""
        return self.stats.get('max_generation', 0)

    @property
    def family_sizes(self) -> Dict[str, int]:
        """各家族规模"""
        return self.stats.get('family_sizes', {})

    @property
    def suspicious_chains(self) -> List[Dict[str, Any]]:
        """可疑复制链"""
        return self.stats.get('suspicious_chains', [])

    def get_family_details(self) -> List[Dict[str, Any]]:
        """获取各家族的详细信息"""
        # 找出所有根节点
        roots = [node_id for node_id, node in self.nodes.items() if node.parent is None]

        families = []
        for root_id in roots:
            family_nodes = self._get_family_members(root_id)
            family_info = {
                'root_id': root_id,
                'size': len(family_nodes),
                'members': []
            }

            for node_id in family_nodes:
                node = self.nodes[node_id]
                member_info = {
                    'id': node.id,
                    'depth': node.depth,
                    'generation': node.generation,
                    'similarity_to_parent': node.similarity_score if node.parent else None,
                    'num_children': len(node.children),
                }
                family_info['members'].append(member_info)

            families.append(family_info)

        return sorted(families, key=lambda x: x['size'], reverse=True)

    def _get_family_members(self, root_id: str) -> List[str]:
        """获取家族所有成员"""
        members = [root_id]
        queue = [root_id]

        while queue:
            current_id = queue.pop(0)
            current = self.nodes[current_id]
            for child_id in current.children:
                members.append(child_id)
                queue.append(child_id)

        return members

    def get_copy_statistics(self) -> Dict[str, Any]:
        """获取复制统计信息"""
        total_copies = 0
        total_independent = 0

        for node in self.nodes.values():
            if node.parent is not None:
                total_copies += 1
            else:
                total_independent += 1

        # 计算复制比例
        total = total_copies + total_independent
        copy_ratio = total_copies / total if total > 0 else 0

        # 按相似度分布统计
        similarity_buckets = {
            '0.80-0.85': 0,
            '0.85-0.90': 0,
            '0.90-0.95': 0,
            '0.95-1.00': 0,
        }

        for node in self.nodes.values():
            if node.parent is not None:
                sim = node.similarity_score
                if sim >= 0.80 and sim < 0.85:
                    similarity_buckets['0.80-0.85'] += 1
                elif sim >= 0.85 and sim < 0.90:
                    similarity_buckets['0.85-0.90'] += 1
                elif sim >= 0.90 and sim < 0.95:
                    similarity_buckets['0.90-0.95'] += 1
                elif sim >= 0.95:
                    similarity_buckets['0.95-1.00'] += 1

        return {
            'total_records': total,
            'copied_records': total_copies,
            'independent_records': total_independent,
            'copy_ratio': round(copy_ratio, 4),
            'similarity_distribution': similarity_buckets,
        }


def load_family_tree_json(file_path: str) -> Tuple[Dict[str, FamilyNode], Dict[str, Any]]:
    """加载家族树 JSON 文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    nodes = {}
    for node_id, node_data in data.get('nodes', {}).items():
        nodes[node_id] = FamilyNode.from_dict(node_data)

    # 重建统计信息
    stats = {
        'num_nodes': data.get('num_nodes', len(nodes)),
        'num_families': data.get('num_families', 0),
        'max_depth': data.get('max_depth', 0),
        'max_generation': data.get('max_generation', 0),
        'family_sizes': {},
        'suspicious_chains': [],
    }

    # 重新计算 family_sizes
    roots = [node_id for node_id, node in nodes.items() if node.parent is None]
    for root_id in roots:
        stats['family_sizes'][root_id] = _count_descendants(nodes, root_id)

    # 重新计算 suspicious_chains
    stats['suspicious_chains'] = _find_suspicious_chains(nodes)

    return nodes, stats


def _count_descendants(nodes: Dict[str, FamilyNode], node_id: str) -> int:
    """计算后代的数量"""
    count = 0
    queue = [node_id]
    while queue:
        current_id = queue.pop(0)
        current = nodes.get(current_id)
        if current:
            for child_id in current.children:
                count += 1
                queue.append(child_id)
    return count


def _find_suspicious_chains(nodes: Dict[str, FamilyNode], threshold: float = 0.95, min_length: int = 3) -> List[Dict[str, Any]]:
    """找出可疑的复制链"""
    suspicious = []

    for node in nodes.values():
        if node.parent is not None and node.similarity_score >= threshold:
            chain = _trace_chain(nodes, node.id)
            if len(chain) >= min_length:
                avg_sim = sum(nodes[c].similarity_score for c in chain[1:]) / (len(chain) - 1) if len(chain) > 1 else 1.0
                suspicious.append({
                    'chain': chain,
                    'length': len(chain),
                    'avg_similarity': round(avg_sim, 4),
                    'root_id': chain[0],
                    'leaf_id': chain[-1],
                })

    # 按长度排序
    suspicious.sort(key=lambda x: x['length'], reverse=True)
    return suspicious


def _trace_chain(nodes: Dict[str, FamilyNode], node_id: str) -> List[str]:
    """追踪从根到该节点的完整链"""
    chain = []
    current = nodes.get(node_id)
    while current:
        chain.append(current.id)
        current = nodes.get(current.parent) if current.parent else None
    return list(reversed(chain))


class ReportGenerator:
    """报告生成器"""

    def __init__(self, config: Optional[LineageReportConfig] = None):
        self.config = config or LineageReportConfig()
        self._jinja_env: Optional[Environment] = None
        self._lineage_tracer: Optional[LineageTracer] = None

    @property
    def lineage_tracer(self) -> LineageTracer:
        """获取血缘溯源追踪器"""
        if self._lineage_tracer is None:
            # 使用空节点字典，稍后通过 load_family_tree_json 设置
            self._lineage_tracer = LineageTracer({})
        return self._lineage_tracer

    @property
    def jinja_env(self) -> Environment:
        """获取 Jinja2 环境"""
        if self._jinja_env is None:
            template_dir = Path(__file__).parent.parent.parent / 'templates'
            if template_dir.exists():
                self._jinja_env = Environment(
                    loader=FileSystemLoader(str(template_dir)),
                    autoescape=select_autoescape(['html', 'xml'])
                )
            else:
                # 如果 templates 目录不存在，使用内置模板
                self._jinja_env = Environment(
                    autoescape=select_autoescape(['html', 'xml'])
                )
        return self._jinja_env

    def detect_anomalies(
        self,
        nodes: Dict[str, FamilyNode],
        config: Optional[AnomalyDetectionConfig] = None
    ) -> Dict[str, Any]:
        """检测血缘异常并返回摘要

        Args:
            nodes: 家族树节点字典
            config: 异常检测配置

        Returns:
            异常检测摘要字典
        """
        detector = AnomalyDetector(nodes, config)
        return detector.get_anomaly_summary()

    def generate_json_report(
        self,
        nodes: Dict[str, FamilyNode],
        stats: Dict[str, Any],
        output_path: str
    ) -> str:
        """生成 JSON 格式报告

        Args:
            nodes: 家族树节点字典
            stats: 统计信息
            output_path: 输出文件路径

        Returns:
            报告文件路径
        """
        summary = LineageSummary(nodes, stats)
        copy_stats = summary.get_copy_statistics()

        report = {
            'report_info': {
                'generated_at': datetime.now().isoformat(),
                'tool': 'EMR DNA Lineage Tracker',
                'version': '1.0.0',
            },
            'summary': {
                'total_records': summary.num_records,
                'num_families': summary.num_families,
                'max_depth': summary.max_depth,
                'max_generation': summary.max_generation,
                'copy_statistics': copy_stats,
            },
            'family_details': summary.get_family_details(),
            'suspicious_chains': summary.suspicious_chains[:self.config.max_chain_display],
            'anomaly_detection': self.detect_anomalies(nodes),
            'nodes': {}
        }

        # 添加节点信息
        for node_id, node in nodes.items():
            node_dict = {
                'id': node.id,
                'depth': node.depth,
                'generation': node.generation,
                'parent': node.parent,
                'children': node.children,
                'similarity_score': node.similarity_score,
            }
            if self.config.include_text:
                node_dict['text'] = node.text
            if node.metadata:
                node_dict['metadata'] = node.metadata
            report['nodes'][node_id] = node_dict

        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        return output_path

    def generate_html_report(
        self,
        nodes: Dict[str, FamilyNode],
        stats: Dict[str, Any],
        output_path: str
    ) -> str:
        """生成 HTML 格式报告

        Args:
            nodes: 家族树节点字典
            stats: 统计信息
            output_path: 输出文件路径

        Returns:
            报告文件路径
        """
        summary = LineageSummary(nodes, stats)
        copy_stats = summary.get_copy_statistics()

        # 准备数据
        data = {
            'report_info': {
                'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'tool': 'EMR DNA Lineage Tracker',
                'version': '1.0.0',
            },
            'summary': {
                'total_records': summary.num_records,
                'num_families': summary.num_families,
                'max_depth': summary.max_depth,
                'max_generation': summary.max_generation,
                'copy_statistics': copy_stats,
            },
            'family_details': summary.get_family_details(),
            'suspicious_chains': summary.suspicious_chains[:self.config.max_chain_display],
            'anomaly_detection': self.detect_anomalies(nodes),
            'nodes': {node_id: {
                'id': node.id,
                'depth': node.depth,
                'generation': node.generation,
                'parent': node.parent,
                'children': node.children,
                'similarity_score': node.similarity_score,
            } for node_id, node in nodes.items()},
        }

        # 使用 Jinja2 模板渲染
        template = self.jinja_env.get_template('report_template.html')
        html_content = template.render(**data)

        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        return output_path

    def generate_text_summary(
        self,
        nodes: Dict[str, FamilyNode],
        stats: Dict[str, Any]
    ) -> str:
        """生成文本格式摘要

        Args:
            nodes: 家族树节点字典
            stats: 统计信息

        Returns:
            文本摘要
        """
        summary = LineageSummary(nodes, stats)
        copy_stats = summary.get_copy_statistics()

        lines = []
        lines.append("=" * 60)
        lines.append("病历血缘分析报告")
        lines.append("=" * 60)
        lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"工具版本: EMR DNA Lineage Tracker v1.0.0")
        lines.append("")

        lines.append("【摘要统计】")
        lines.append(f"  总病历数: {summary.num_records}")
        lines.append(f"  家族数量: {summary.num_families}")
        lines.append(f"  最大深度: {summary.max_depth}")
        lines.append(f"  最大代数: {summary.max_generation}")
        lines.append("")

        lines.append("【复制统计】")
        lines.append(f"  独立书写: {copy_stats['independent_records']}")
        lines.append(f"  复制病历: {copy_stats['copied_records']}")
        lines.append(f"  复制比例: {copy_stats['copy_ratio']:.2%}")
        lines.append(f"  相似度分布:")
        for bucket, count in copy_stats['similarity_distribution'].items():
            lines.append(f"    {bucket}: {count}")
        lines.append("")

        if summary.suspicious_chains:
            lines.append("【可疑复制链】(相似度>=95%, 3代以上)")
            for i, chain_info in enumerate(summary.suspicious_chains[:5], 1):
                lines.append(f"  链 {i}: 长度={chain_info['length']}, 平均相似度={chain_info['avg_similarity']:.4f}")
                lines.append(f"    路径: {' -> '.join(chain_info['chain'])}")
            lines.append("")

        lines.append("【家族详情】")
        families = summary.get_family_details()
        for i, family in enumerate(families[:10], 1):
            lines.append(f"  家族 {i}: 根节点={family['root_id']}, 规模={family['size']}")
        if len(families) > 10:
            lines.append(f"  ... 还有 {len(families) - 10} 个家族")

        lines.append("")
        lines.append("=" * 60)

        return "\n".join(lines)

    def generate_trace_report(
        self,
        nodes: Dict[str, FamilyNode],
        record_id: str
    ) -> Dict[str, Any]:
        """生成指定病历的溯源报告

        Args:
            nodes: 家族树节点字典
            record_id: 要溯源的病历ID

        Returns:
            溯源报告字典
        """
        tracer = LineageTracer(nodes)
        return tracer.generate_trace_report(record_id)

    def generate_trace_reports(
        self,
        nodes: Dict[str, FamilyNode],
        record_ids: Optional[List[str]] = None,
        suspicious_only: bool = False,
        threshold: float = 0.8
    ) -> List[Dict[str, Any]]:
        """批量生成溯源报告

        Args:
            nodes: 家族树节点字典
            record_ids: 要溯源的病历ID列表（None表示所有病历）
            suspicious_only: 是否只生成可疑病历的溯源报告
            threshold: 可疑相似度阈值

        Returns:
            溯源报告列表
        """
        tracer = LineageTracer(nodes)
        reports = []

        # 确定要生成报告的病历ID
        target_ids = record_ids if record_ids else list(nodes.keys())

        # 如果只生成可疑病历的报告，筛选出可疑的
        if suspicious_only:
            suspicious_ids = []
            for node_id in target_ids:
                node = nodes.get(node_id)
                if node and node.parent is not None and node.similarity_score >= threshold:
                    suspicious_ids.append(node_id)
            target_ids = suspicious_ids

        # 生成每个病历的溯源报告
        for record_id in target_ids:
            report = tracer.generate_trace_report(record_id)
            reports.append(report)

        # 按可疑程度和血缘深度排序
        reports.sort(key=lambda x: (
            {'high': 0, 'medium': 1, 'low': 2}.get(x['suspicious_level'], 3),
            -x['max_generation']
        ))

        return reports

    def generate_trace_json_report(
        self,
        nodes: Dict[str, FamilyNode],
        record_ids: Optional[List[str]] = None,
        suspicious_only: bool = False,
        threshold: float = 0.8,
        output_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """生成溯源报告（JSON格式）

        Args:
            nodes: 家族树节点字典
            record_ids: 要溯源的病历ID列表
            suspicious_only: 是否只生成可疑病历的溯源报告
            threshold: 可疑相似度阈值
            output_path: 输出文件路径（可选）

        Returns:
            溯源报告字典
        """
        reports = self.generate_trace_reports(
            nodes, record_ids, suspicious_only, threshold
        )

        report_data = {
            'report_info': {
                'generated_at': datetime.now().isoformat(),
                'tool': 'EMR DNA Lineage Tracker',
                'version': '1.0.0',
            },
            'summary': {
                'total_traces': len(reports),
                'high_suspicious': sum(1 for r in reports if r['suspicious_level'] == 'high'),
                'medium_suspicious': sum(1 for r in reports if r['suspicious_level'] == 'medium'),
                'low_suspicious': sum(1 for r in reports if r['suspicious_level'] == 'low'),
            },
            'traces': reports
        }

        # 如果指定了输出路径，保存到文件
        if output_path:
            os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(report_data, f, ensure_ascii=False, indent=2)

        return report_data

    def generate_trace_text_report(
        self,
        nodes: Dict[str, FamilyNode],
        record_ids: Optional[List[str]] = None,
        suspicious_only: bool = False,
        threshold: float = 0.8
    ) -> str:
        """生成溯源报告（文本格式）

        Args:
            nodes: 家族树节点字典
            record_ids: 要溯源的病历ID列表
            suspicious_only: 是否只生成可疑病历的溯源报告
            threshold: 可疑相似度阈值

        Returns:
            文本格式的溯源报告
        """
        reports = self.generate_trace_reports(
            nodes, record_ids, suspicious_only, threshold
        )

        lines = []
        lines.append("=" * 60)
        lines.append("病历血缘溯源报告")
        lines.append("=" * 60)
        lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"工具版本: EMR DNA Lineage Tracker v1.0.0")
        lines.append("")

        lines.append(f"【统计摘要】")
        lines.append(f"  总溯源数: {len(reports)}")
        lines.append(f"  高可疑: {sum(1 for r in reports if r['suspicious_level'] == 'high')}")
        lines.append(f"  中可疑: {sum(1 for r in reports if r['suspicious_level'] == 'medium')}")
        lines.append(f"  低可疑: {sum(1 for r in reports if r['suspicious_level'] == 'low')}")
        lines.append("")

        if not reports:
            lines.append("未发现需要溯源的病历。")
        else:
            lines.append("【溯源详情】")
            for i, report in enumerate(reports[:20], 1):
                lines.append(f"\n  --- 溯源 {i}: {report['target_record_id']} ---")
                lines.append(f"  可疑程度: {report['suspicious_level']}")
                lines.append(f"  血缘深度: {report['max_generation']} 代")
                lines.append(f"  血缘质量评分: {report['lineage_quality_score']:.4f}")
                lines.append(f"  复制比例: {report['copy_ratio']:.2%}")
                lines.append(f"  祖先数: {report['ancestors']['count']}")
                lines.append(f"  后代数: {report['descendants']['count']}")

                if report['ancestors']['chain']:
                    lines.append(f"  祖先链:")
                    for ancestor in report['ancestors']['chain']:
                        sim = ancestor['similarity_score']
                        lines.append(f"    - {ancestor['id']} (相似度: {sim:.2%})")

                if report['descendants']['members']:
                    lines.append(f"  后代:")
                    for descendant in report['descendants']['members'][:5]:
                        sim = descendant['similarity_score']
                        lines.append(f"    - {descendant['id']} (相似度: {sim:.2%})")

            if len(reports) > 20:
                lines.append(f"\n  ... 还有 {len(reports) - 20} 个溯源报告未显示")

        lines.append("")
        lines.append("=" * 60)

        return "\n".join(lines)


def generate_llm_narration(
    nodes: Dict[str, FamilyNode],
    stats: Dict[str, Any],
    model: str = "gpt-3.5-turbo",
    api_key: Optional[str] = None
) -> Optional[str]:
    """使用 LLM 生成血缘叙述（可选功能）

    Args:
        nodes: 家族树节点字典
        stats: 统计信息
        model: 使用的模型
        api_key: OpenAI API 密钥

    Returns:
        LLM 生成的叙述文本，失败时返回 None
    """
    if not api_key:
        return None

    try:
        import openai

        summary = LineageSummary(nodes, stats)

        prompt = f"""请分析以下病历血缘数据，并用中文生成一段叙述性报告：

病历血缘分析摘要：
- 总病历数: {summary.num_records}
- 家族数量: {summary.num_families}
- 最大深度: {summary.max_depth}
- 复制比例: {summary.get_copy_statistics()['copy_ratio']:.2%}

请用专业的语气，分析这些数据反映了什么情况，特别关注：
1. 复制行为的普遍程度
2. 哪些家族可能存在批量复制的问题
3. 对医院病历质量管理的建议

叙述应该客观、专业，适合提交给科室主任或医务处阅读。
"""

        response = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": "你是一位专业的医院病历质量管理专家。"},
                {"role": "user", "content": prompt}
            ],
            api_key=api_key,
        )

        return response.choices[0].message.content

    except Exception:
        return None


def report_generator_main():
    """CLI 主函数"""
    parser = argparse.ArgumentParser(description='病历血缘报告生成工具')
    parser.add_argument('--family-tree', required=True, help='输入家族树文件路径 (.json)')
    parser.add_argument('--output', required=True, help='输出目录或文件路径')
    parser.add_argument('--format', default='text',
                        choices=['json', 'html', 'text', 'all'],
                        help='输出格式')
    parser.add_argument('--include-text', action='store_true',
                        help='在报告中包含病历文本')
    parser.add_argument('--llm-narration', action='store_true',
                        help='启用 LLM 生成血缘叙述')
    parser.add_argument('--model', default='gpt-3.5-turbo',
                        help='LLM 模型名称')
    parser.add_argument('--api-key', default=None,
                        help='OpenAI API 密钥（也可通过 OPENAI_API_KEY 环境变量设置）')

    args = parser.parse_args()

    # 加载家族树
    nodes, stats = load_family_tree_json(args.family_tree)

    print(f"加载家族树:")
    print(f"  - 节点数: {len(nodes)}")
    print(f"  - 家族数: {stats.get('num_families', 0)}")

    # 配置
    config = LineageReportConfig(
        include_text=args.include_text,
        include_llm_narration=args.llm_narration,
        llm_model=args.model,
        openai_api_key=args.api_key or os.environ.get('OPENAI_API_KEY')
    )

    generator = ReportGenerator(config)

    # 生成报告
    output_dir = args.output
    if args.format == 'all':
        formats = ['json', 'html', 'text']
    else:
        formats = [args.format]

    for fmt in formats:
        if fmt == 'json':
            output_path = os.path.join(output_dir, 'lineage_report.json')
            generator.generate_json_report(nodes, stats, output_path)
            print(f"  - JSON 报告: {output_path}")

        elif fmt == 'html':
            output_path = os.path.join(output_dir, 'lineage_report.html')
            generator.generate_html_report(nodes, stats, output_path)
            print(f"  - HTML 报告: {output_path}")

        elif fmt == 'text':
            text_summary = generator.generate_text_summary(nodes, stats)
            print("\n" + text_summary)

    # LLM 叙述（如果启用）
    if args.llm_narration:
        print("\n正在生成 LLM 叙述...")
        narration = generate_llm_narration(
            nodes, stats,
            model=args.model,
            api_key=config.openai_api_key
        )
        if narration:
            print("\n【LLM 血缘叙述】")
            print(narration)
        else:
            print("  LLM 叙述生成失败（请检查 API 密钥）")


if __name__ == '__main__':
    report_generator_main()