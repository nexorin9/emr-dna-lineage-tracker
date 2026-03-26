"""
病历血缘溯源模块
追踪特定病历的血缘链，生成溯源报告
"""

import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional, Set, Tuple
from dataclasses import dataclass, field

try:
    from .family_tree import FamilyNode
except ImportError:
    from family_tree import FamilyNode


@dataclass
class LineageNode:
    """溯源节点"""
    id: str
    similarity_score: float = 0.0
    depth: int = 0
    generation: int = 0
    is_origin: bool = False  # 是否为源头病历


@dataclass
class LineageTrace:
    """血缘追踪结果"""
    record_id: str
    ancestors: List[LineageNode] = field(default_factory=list)  # 祖先链
    descendants: List[LineageNode] = field(default_factory=list)  # 后代链
    max_generation: int = 0
    lineage_quality_score: float = 0.0
    copy_ratio: float = 0.0
    suspicious_level: str = 'low'  # 可疑程度：low, medium, high


class LineageTracer:
    """血缘溯源追踪器"""

    def __init__(self, nodes: Dict[str, FamilyNode]):
        """
        Args:
            nodes: 家族树节点字典
        """
        self.nodes = nodes

    def trace_ancestors(self, record_id: str) -> List[LineageNode]:
        """追踪指定病历的祖先链（向前追踪）

        Args:
            record_id: 病历ID

        Returns:
            祖先节点列表，从最近的父节点到最远的祖先
        """
        if record_id not in self.nodes:
            return []

        ancestors = []
        current_id: Optional[str] = record_id
        visited: Set[str] = set()

        while True:
            if current_id is None:
                break

            if current_id in visited:
                break  # 防止循环引用

            visited.add(current_id)

            current = self.nodes.get(current_id)
            if current is None or current.parent is None:
                break

            parent_id = current.parent
            parent_node = self.nodes.get(parent_id)

            if parent_node is None:
                break

            ancestors.append(LineageNode(
                id=parent_id,
                similarity_score=current.similarity_score,
                depth=parent_node.depth,
                generation=parent_node.generation,
                is_origin=(parent_node.parent is None)
            ))

            current_id = parent_id

        return ancestors

    def trace_descendants(self, record_id: str) -> List[LineageNode]:
        """追踪指定病历的后代链（向后追踪）

        Args:
            record_id: 病历ID

        Returns:
            后代节点列表
        """
        if record_id not in self.nodes:
            return []

        descendants = []
        queue: List[Tuple[str, float, int]] = [(record_id, 1.0, 0)]  # (id, accumulated_similarity, depth)
        visited: Set[str] = set()

        while queue:
            current_id, parent_sim, depth = queue.pop(0)

            if current_id in visited:
                continue
            visited.add(current_id)

            current = self.nodes.get(current_id)
            if current is None:
                continue

            for child_id in current.children:
                if child_id in visited:
                    continue

                child_node = self.nodes.get(child_id)
                if child_node is None:
                    continue

                # 累积相似度（越往下越低）
                accumulated_sim = parent_sim * child_node.similarity_score

                descendants.append(LineageNode(
                    id=child_id,
                    similarity_score=child_node.similarity_score,
                    depth=depth + 1,
                    generation=child_node.generation,
                    is_origin=False
                ))

                queue.append((child_id, accumulated_sim, depth + 1))

        # 按深度排序
        descendants.sort(key=lambda x: (x.depth, -x.similarity_score))

        return descendants

    def calculate_lineage_depth(self, record_id: str) -> int:
        """计算血缘深度（最大复制代数）

        从该病历往前追溯有多少代祖先

        Args:
            record_id: 病历ID

        Returns:
            最大复制代数（0表示没有祖先，即独立病历）
        """
        ancestors = self.trace_ancestors(record_id)
        return len(ancestors)

    def calculate_lineage_quality_score(
        self,
        record_id: str,
        similarity_weight: float = 0.7,
        generation_weight: float = 0.3
    ) -> float:
        """计算血缘质量评分（基于复制比例和代数）

        评分规则：
        - 相似度得分：高相似度（如>=0.95）得高分，表示可能是复制
        - 代数得分：代数越深得分越高（可能是多代复制）

        综合得分 = similarity_weight * 相似度得分 + generation_weight * 代数得分

        Args:
            record_id: 病历ID
            similarity_weight: 相似度权重
            generation_weight: 代数权重

        Returns:
            血缘质量评分（0-1之间）
        """
        if record_id not in self.nodes:
            return 0.0

        current = self.nodes.get(record_id)
        if current is None:
            return 0.0

        # 计算相似度得分
        if current.parent is not None:
            # 相似度高（接近1）表示可疑复制
            similarity_score = current.similarity_score
        else:
            # 没有父节点，相似度得分为0
            similarity_score = 0.0

        # 计算代数得分（经过多少代复制）
        lineage_depth = self.calculate_lineage_depth(record_id)
        max_expected_depth = 5  # 假设最多5代复制是合理的
        generation_score = min(lineage_depth / max_expected_depth, 1.0)

        # 综合得分
        quality_score = similarity_weight * similarity_score + generation_weight * generation_score

        return round(quality_score, 4)

    def calculate_copy_ratio(self, record_id: str) -> float:
        """计算复制比例（该病历被复制的程度）

        考虑所有后代的复制情况

        Args:
            record_id: 病历ID

        Returns:
            复制比例（被复制的后代数/所有后代数）
        """
        if record_id not in self.nodes:
            return 0.0

        current = self.nodes.get(record_id)
        if current is None:
            return 0.0

        if not current.children:
            return 0.0

        # 直接后代中复制的比例
        copied_count = 0
        for child_id in current.children:
            child = self.nodes.get(child_id)
            if child and child.similarity_score >= 0.8:
                copied_count += 1

        return round(copied_count / len(current.children), 4)

    def trace_full_lineage(self, record_id: str) -> LineageTrace:
        """完整血缘追踪

        Args:
            record_id: 病历ID

        Returns:
            完整的血缘追踪结果
        """
        if record_id not in self.nodes:
            return LineageTrace(record_id=record_id)

        ancestors = self.trace_ancestors(record_id)
        descendants = self.trace_descendants(record_id)
        max_generation = self.calculate_lineage_depth(record_id)
        quality_score = self.calculate_lineage_quality_score(record_id)
        copy_ratio = self.calculate_copy_ratio(record_id)

        # 计算可疑程度
        suspicious_level = 'low'
        if quality_score >= 0.8 or max_generation >= 4:
            suspicious_level = 'high'
        elif quality_score >= 0.5 or max_generation >= 2:
            suspicious_level = 'medium'

        return LineageTrace(
            record_id=record_id,
            ancestors=ancestors,
            descendants=descendants,
            max_generation=max_generation,
            lineage_quality_score=quality_score,
            copy_ratio=copy_ratio,
            suspicious_level=suspicious_level
        )

    def generate_trace_report(self, record_id: str) -> Dict[str, Any]:
        """生成血缘溯源报告

        Args:
            record_id: 病历ID

        Returns:
            溯源报告字典
        """
        trace = self.trace_full_lineage(record_id)

        report = {
            'target_record_id': record_id,
            'max_generation': trace.max_generation,
            'lineage_quality_score': trace.lineage_quality_score,
            'copy_ratio': trace.copy_ratio,
            'ancestors': {
                'count': len(trace.ancestors),
                'chain': [
                    {
                        'id': node.id,
                        'similarity_score': node.similarity_score,
                        'depth': node.depth,
                        'generation': node.generation,
                        'is_origin': node.is_origin
                    }
                    for node in trace.ancestors
                ]
            },
            'descendants': {
                'count': len(trace.descendants),
                'members': [
                    {
                        'id': node.id,
                        'similarity_score': node.similarity_score,
                        'depth': node.depth,
                        'generation': node.generation
                    }
                    for node in trace.descendants
                ]
            }
        }

        # 标记可疑程度
        report['suspicious_level'] = trace.suspicious_level

        # 生成溯源叙述
        report['narrative'] = self._generate_narrative(trace)

        return report

    def _generate_narrative(self, trace: LineageTrace) -> str:
        """生成血缘溯源叙述文本"""
        lines = []

        if not trace.ancestors and not trace.descendants:
            return f"病历 {trace.record_id} 为独立书写病历，无明显的血缘关联。"

        lines.append(f"病历 {trace.record_id} 血缘溯源报告：")

        if trace.ancestors:
            lines.append(f"\n【祖先链】（共 {len(trace.ancestors)} 代）")
            for i, node in enumerate(reversed(trace.ancestors), 1):
                sim_str = f"{node.similarity_score:.2%}"
                lines.append(f"  第 {i} 代祖先：{node.id}（相似度：{sim_str}）")

        if trace.descendants:
            lines.append(f"\n【后代】（共 {len(trace.descendants)} 个子节点）")
            # 只显示前5个
            for node in trace.descendants[:5]:
                sim_str = f"{node.similarity_score:.2%}"
                lines.append(f"  - {node.id}（相似度：{sim_str}，深度：{node.depth}）")
            if len(trace.descendants) > 5:
                lines.append(f"  ... 还有 {len(trace.descendants) - 5} 个后代")

        lines.append(f"\n【综合评估】")
        lines.append(f"  血缘深度：{trace.max_generation} 代")
        lines.append(f"  血缘质量评分：{trace.lineage_quality_score:.2f}")
        lines.append(f"  复制比例：{trace.copy_ratio:.2%}")
        lines.append(f"  可疑程度：{trace.suspicious_level}")

        return "\n".join(lines)


def load_family_tree_from_json(file_path: str) -> Dict[str, FamilyNode]:
    """从 JSON 文件加载家族树"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    nodes = {}
    for node_id, node_data in data.get('nodes', {}).items():
        nodes[node_id] = FamilyNode.from_dict(node_data)

    return nodes


def lineage_tracer_main():
    """CLI 主函数"""
    parser = argparse.ArgumentParser(description='病历血缘溯源工具')
    parser.add_argument('--family-tree', required=True, help='输入家族树文件路径 (.json)')
    parser.add_argument('--record-id', required=True, help='要溯源的病历ID')
    parser.add_argument('--output', help='输出文件路径（可选，默认输出到控制台）')
    parser.add_argument('--format', default='text',
                        choices=['text', 'json'],
                        help='输出格式')

    args = parser.parse_args()

    # 加载家族树
    nodes = load_family_tree_from_json(args.family_tree)

    print(f"加载家族树:")
    print(f"  - 节点数: {len(nodes)}")

    # 创建溯源器
    tracer = LineageTracer(nodes)

    # 生成溯源报告
    report = tracer.generate_trace_report(args.record_id)

    if args.format == 'json':
        output = json.dumps(report, ensure_ascii=False, indent=2)
    else:
        output = report['narrative']

    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(output)
        print(f"\n溯源报告已保存到: {args.output}")
    else:
        print("\n" + output)


if __name__ == '__main__':
    lineage_tracer_main()