"""
病历血缘异常检测模块
基于血缘树结构检测异常模式
"""

import json
import argparse
from typing import Dict, List, Any, Optional, Set, Tuple
from dataclasses import dataclass, field, asdict
from collections import defaultdict, deque
from enum import Enum

try:
    from .family_tree import FamilyNode
except ImportError:
    from family_tree import FamilyNode


class AnomalyType(Enum):
    """异常类型枚举"""
    LARGE_FAMILY = "large_family"           # 超大家族
    EXCESSIVE_DEPTH = "excessive_depth"     # 深度异常
    TIME_REVERSAL = "time_reversal"         # 时间倒置
    CIRCULAR_REFERENCE = "circular_reference"  # 循环引用
    RAPID_REPLICATION = "rapid_replication"  # 快速连续复制
    UNUSUAL_SIMILARITY = "unusual_similarity"  # 异常高/低相似度


@dataclass
class Anomaly:
    """异常信息类"""
    type: AnomalyType
    severity: str  # high, medium, low
    description: str
    affected_nodes: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'type': self.type.value,
            'severity': self.severity,
            'description': self.description,
            'affected_nodes': self.affected_nodes,
            'details': self.details,
        }


@dataclass
class AnomalyDetectionConfig:
    """异常检测配置"""
    max_family_size: int = 50              # 家族最大节点数
    max_depth: int = 10                   # 最大血缘深度
    max_generation: int = 15               # 最大代数
    min_similarity_threshold: float = 0.5   # 最小相似度阈值（低于此值可能异常）
    max_similarity_threshold: float = 1.0  # 最大相似度阈值
    suspicious_similarity: float = 0.98    # 可疑相似度（几乎完全相同）
    rapid_replication_threshold: float = 0.99  # 快速连续复制阈值
    time_field: str = "timestamp"          # 时间字段名


class AnomalyDetector:
    """血缘异常检测器"""

    def __init__(self, nodes: Dict[str, FamilyNode], config: Optional[AnomalyDetectionConfig] = None):
        """
        Args:
            nodes: 家族树节点字典
            config: 异常检测配置
        """
        self.nodes = nodes
        self.config = config or AnomalyDetectionConfig()
        self._anomalies: List[Anomaly] = []
        self._family_cache: Dict[Optional[str], List[str]] = {}

    def detect_all(self) -> List[Anomaly]:
        """执行所有异常检测

        Returns:
            异常列表
        """
        self._anomalies = []

        # 1. 检测超大家族
        self._detect_large_families()

        # 2. 检测深度异常
        self._detect_excessive_depth()

        # 3. 检测时间倒置
        self._detect_time_reversal()

        # 4. 检测循环引用
        self._detect_circular_references()

        # 5. 检测快速连续复制
        self._detect_rapid_replication()

        # 6. 检测异常相似度
        self._detect_unusual_similarity()

        return self._anomalies

    def _detect_large_families(self) -> None:
        """检测超大家族（节点数超过阈值）"""
        # 按根节点分组，构建家族
        families = self._build_families()

        for root_id, family_nodes in families.items():
            family_size = len(family_nodes)

            if family_size > self.config.max_family_size:
                # 计算严重程度
                # severity based on how much the family exceeds the limit
                excess_ratio = family_size / self.config.max_family_size
                if excess_ratio <= 1.1:
                    severity = "high"  # barely exceeds limit
                elif excess_ratio <= 1.2:
                    severity = "medium"  # moderately exceeds limit
                elif excess_ratio <= 1.5:
                    severity = "low"  # significantly exceeds limit
                else:
                    severity = "critical"  # far exceeds limit

                anomaly = Anomaly(
                    type=AnomalyType.LARGE_FAMILY,
                    severity=severity,
                    description=f"家族规模过大：{family_size} 个节点（阈值：{self.config.max_family_size}）",
                    affected_nodes=[root_id] + family_nodes,
                    details={
                        'family_size': family_size,
                        'threshold': self.config.max_family_size,
                        'root_id': root_id,
                        'member_ids': family_nodes,
                    }
                )
                self._anomalies.append(anomaly)

    def _detect_excessive_depth(self) -> None:
        """检测血缘深度超过合理范围"""
        for node_id, node in self.nodes.items():
            # 检查 depth
            if node.depth > self.config.max_depth:
                severity = "high" if node.depth > self.config.max_depth * 2 else "medium"

                # 追溯完整链
                chain = self._trace_chain(node_id)

                anomaly = Anomaly(
                    type=AnomalyType.EXCESSIVE_DEPTH,
                    severity=severity,
                    description=f"血缘深度异常：{node_id} 深度为 {node.depth}（阈值：{self.config.max_depth}）",
                    affected_nodes=chain,
                    details={
                        'node_id': node_id,
                        'depth': node.depth,
                        'threshold': self.config.max_depth,
                        'chain': chain,
                        'chain_length': len(chain),
                    }
                )
                self._anomalies.append(anomaly)

            # 检查 generation
            if node.generation > self.config.max_generation:
                severity = "high" if node.generation > self.config.max_generation * 2 else "medium"

                chain = self._trace_chain(node_id)

                anomaly = Anomaly(
                    type=AnomalyType.EXCESSIVE_DEPTH,
                    severity=severity,
                    description=f"代数异常：{node_id} 代数为 {node.generation}（阈值：{self.config.max_generation}）",
                    affected_nodes=chain,
                    details={
                        'node_id': node_id,
                        'generation': node.generation,
                        'threshold': self.config.max_generation,
                        'chain': chain,
                        'chain_length': len(chain),
                    }
                )
                self._anomalies.append(anomaly)

    def _detect_time_reversal(self) -> None:
        """检测子病历时间早于父病历"""
        for node_id, node in self.nodes.items():
            if node.parent is None:
                continue

            parent_node = self.nodes.get(node.parent)
            if parent_node is None:
                continue

            # 检查 metadata 中的时间字段
            child_time = node.metadata.get(self.config.time_field)
            parent_time = parent_node.metadata.get(self.config.time_field)

            if child_time and parent_time:
                # 如果时间可以比较
                try:
                    if isinstance(child_time, str) and isinstance(parent_time, str):
                        # ISO 格式时间比较
                        if child_time < parent_time:
                            severity = "high"

                            anomaly = Anomaly(
                                type=AnomalyType.TIME_REVERSAL,
                                severity=severity,
                                description=f"时间倒置：子病历 {node_id} 时间早于父病历 {node.parent}",
                                affected_nodes=[node_id, node.parent],
                                details={
                                    'child_id': node_id,
                                    'parent_id': node.parent,
                                    'child_time': child_time,
                                    'parent_time': parent_time,
                                }
                            )
                            self._anomalies.append(anomaly)
                except (ValueError, TypeError):
                    pass

    def _detect_circular_references(self) -> None:
        """检测循环引用（病历引用形成环）"""
        visited: Set[str] = set()
        rec_stack: Set[str] = set()

        def dfs(node_id: str, path: List[str]) -> Optional[List[str]]:
            """DFS 检测环"""
            if node_id in rec_stack:
                # 找到环了
                cycle_start = path.index(node_id)
                return path[cycle_start:] + [node_id]

            if node_id in visited:
                return None

            visited.add(node_id)
            rec_stack.add(node_id)
            path.append(node_id)

            node = self.nodes.get(node_id)
            if node and node.parent:
                result = dfs(node.parent, path[:])
                if result:
                    return result

            rec_stack.remove(node_id)
            return None

        # 检查每个节点为起点的路径
        for node_id in self.nodes:
            if node_id in visited:
                continue

            visited.clear()
            rec_stack.clear()

            cycle = dfs(node_id, [])
            if cycle:
                severity = "high"

                anomaly = Anomaly(
                    type=AnomalyType.CIRCULAR_REFERENCE,
                    severity=severity,
                    description=f"循环引用：{' -> '.join(cycle)}",
                    affected_nodes=cycle,
                    details={
                        'cycle': cycle,
                        'cycle_length': len(cycle),
                    }
                )
                self._anomalies.append(anomaly)
                break  # 只报告第一个环

    def _detect_rapid_replication(self) -> None:
        """检测快速连续复制（几乎完全相同的连续复制）"""
        for node_id, node in self.nodes.items():
            if node.parent is None:
                continue

            # 检查相似度是否超过快速复制阈值
            if node.similarity_score >= self.config.rapid_replication_threshold:
                parent_node = self.nodes.get(node.parent)
                if parent_node and parent_node.similarity_score >= self.config.rapid_replication_threshold:
                    # 连续两代都是极高相似度
                    chain = self._trace_chain(node_id)

                    severity = "high"

                    anomaly = Anomaly(
                        type=AnomalyType.RAPID_REPLICATION,
                        severity=severity,
                        description=f"快速连续复制：{node_id} 与其父节点相似度 {node.similarity_score:.4f}，且父节点也是高相似度",
                        affected_nodes=chain[-3:] if len(chain) >= 3 else chain,
                        details={
                            'node_id': node_id,
                            'parent_id': node.parent,
                            'node_similarity': node.similarity_score,
                            'parent_similarity': parent_node.similarity_score,
                            'threshold': self.config.rapid_replication_threshold,
                        }
                    )
                    self._anomalies.append(anomaly)

    def _detect_unusual_similarity(self) -> None:
        """检测异常相似度（过高或过低）"""
        for node_id, node in self.nodes.items():
            if node.parent is None:
                continue

            # 检查异常高的相似度（但不是循环复制）
            if node.similarity_score >= self.config.suspicious_similarity:
                # 确认不是真正的原始病历（检查是否有更早的祖先）
                chain = self._trace_chain(node_id)

                # 检查这个链上的相似度
                high_sim_count = 0
                for cid in chain:
                    cn = self.nodes.get(cid)
                    if cn and cn.similarity_score >= self.config.suspicious_similarity:
                        high_sim_count += 1

                if high_sim_count >= 3:
                    severity = "high"

                    anomaly = Anomaly(
                        type=AnomalyType.UNUSUAL_SIMILARITY,
                        severity=severity,
                        description=f"异常高相似度链：{chain[-1]} 所在链上有 {high_sim_count} 个高相似度节点",
                        affected_nodes=chain,
                        details={
                            'chain': chain,
                            'high_sim_count': high_sim_count,
                            'threshold': self.config.suspicious_similarity,
                        }
                    )
                    self._anomalies.append(anomaly)

            # 检查异常低的相似度
            if 0 < node.similarity_score < self.config.min_similarity_threshold:
                severity = "medium"

                anomaly = Anomaly(
                    type=AnomalyType.UNUSUAL_SIMILARITY,
                    severity=severity,
                    description=f"异常低相似度：{node_id} 与父节点 {node.parent} 相似度仅为 {node.similarity_score:.4f}",
                    affected_nodes=[node_id, node.parent],
                    details={
                        'node_id': node_id,
                        'parent_id': node.parent,
                        'similarity': node.similarity_score,
                        'threshold': self.config.min_similarity_threshold,
                    }
                )
                self._anomalies.append(anomaly)

    def _build_families(self) -> Dict[Optional[str], List[str]]:
        """构建家族（按根节点分组）"""
        if self._family_cache:
            return self._family_cache

        families: Dict[Optional[str], List[str]] = defaultdict(list)

        for node_id, node in self.nodes.items():
            # 找到根节点
            root_id = self._find_root(node_id)
            families[root_id].append(node_id)

        self._family_cache = dict(families)
        return self._family_cache

    def _find_root(self, node_id: str) -> Optional[str]:
        """找到节点所属家族的根节点"""
        current = self.nodes.get(node_id)
        if current is None:
            return None

        # 如果没有父节点，自己就是根
        if current.parent is None:
            return node_id

        # 向上追溯到根
        visited: Set[str] = set()
        while current and current.parent:
            if current.id in visited:
                return None  # 环，回到 None 表示不确定
            visited.add(current.id)
            current = self.nodes.get(current.parent)

        return current.id if current else None

    def _trace_chain(self, node_id: str) -> List[str]:
        """追踪从根到该节点的完整链"""
        chain = []
        visited: Set[str] = set()

        current = self.nodes.get(node_id)
        while current:
            if current.id in visited:
                break  # 防止环
            visited.add(current.id)
            chain.append(current.id)
            current = self.nodes.get(current.parent) if current.parent else None

        return list(reversed(chain))

    def get_anomaly_summary(self) -> Dict[str, Any]:
        """获取异常检测摘要

        Returns:
            异常摘要字典
        """
        anomalies = self._anomalies if self._anomalies else self.detect_all()

        # 按类型分组
        by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for a in anomalies:
            by_type[a.type.value].append(a.to_dict())

        # 按严重程度统计
        severity_counts = {
            'high': sum(1 for a in anomalies if a.severity == 'high'),
            'medium': sum(1 for a in anomalies if a.severity == 'medium'),
            'low': sum(1 for a in anomalies if a.severity == 'low'),
        }

        return {
            'total_anomalies': len(anomalies),
            'severity_counts': severity_counts,
            'by_type': dict(by_type),
            'anomalies': [a.to_dict() for a in anomalies],
        }

    def has_critical_anomalies(self) -> bool:
        """是否存在严重（high）异常"""
        anomalies = self._anomalies if self._anomalies else self.detect_all()
        return any(a.severity == 'high' for a in anomalies)


def load_family_tree_for_anomaly(file_path: str) -> Tuple[Dict[str, FamilyNode], Dict[str, Any]]:
    """从文件加载家族树（与 report_generator 兼容）

    Args:
        file_path: 家族树 JSON 文件路径

    Returns:
        (nodes, stats) 元组
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    nodes = {}
    for node_id, node_data in data.get('nodes', {}).items():
        # 处理可能的 None parent
        parent = node_data.get('parent')
        node_data['parent'] = parent if parent else None

        nodes[node_id] = FamilyNode.from_dict(node_data)

    stats = {
        'num_nodes': data.get('num_nodes', len(nodes)),
        'num_families': data.get('num_families', 0),
        'max_depth': data.get('max_depth', 0),
        'max_generation': data.get('max_generation', 0),
    }

    return nodes, stats


def detect_anomalies(
    nodes: Dict[str, FamilyNode],
    config: Optional[AnomalyDetectionConfig] = None
) -> List[Anomaly]:
    """检测血缘异常

    Args:
        nodes: 家族树节点字典
        config: 异常检测配置

    Returns:
        异常列表
    """
    detector = AnomalyDetector(nodes, config)
    return detector.detect_all()


def anomaly_detector_main():
    """CLI 主函数"""
    parser = argparse.ArgumentParser(description='病历血缘异常检测工具')
    parser.add_argument('--tree', required=True, help='输入家族树文件路径 (.json)')
    parser.add_argument('--output', help='输出异常报告文件路径 (.json)')
    parser.add_argument('--max-family-size', type=int, default=50,
                        help='家族最大节点数阈值')
    parser.add_argument('--max-depth', type=int, default=10,
                        help='最大血缘深度阈值')
    parser.add_argument('--max-generation', type=int, default=15,
                        help='最大代数阈值')
    parser.add_argument('--suspicious-similarity', type=float, default=0.98,
                        help='可疑相似度阈值')
    parser.add_argument('--rapid-threshold', type=float, default=0.99,
                        help='快速连续复制阈值')

    args = parser.parse_args()

    # 加载家族树
    nodes, stats = load_family_tree_for_anomaly(args.tree)

    print(f"加载家族树:")
    print(f"  - 节点数: {len(nodes)}")
    print(f"  - 家族数: {stats.get('num_families', 0)}")

    # 配置
    config = AnomalyDetectionConfig(
        max_family_size=args.max_family_size,
        max_depth=args.max_depth,
        max_generation=args.max_generation,
        suspicious_similarity=args.suspicious_similarity,
        rapid_replication_threshold=args.rapid_threshold,
    )

    # 检测异常
    detector = AnomalyDetector(nodes, config)
    anomalies = detector.detect_all()

    # 输出摘要
    summary = detector.get_anomaly_summary()

    print(f"\n异常检测结果:")
    print(f"  - 总异常数: {summary['total_anomalies']}")
    print(f"  - 高严重: {summary['severity_counts']['high']}")
    print(f"  - 中严重: {summary['severity_counts']['medium']}")
    print(f"  - 低严重: {summary['severity_counts']['low']}")

    if summary['by_type']:
        print(f"\n按类型统计:")
        for type_name, items in summary['by_type'].items():
            print(f"  - {type_name}: {len(items)}")

    # 详细异常列表
    if anomalies:
        print(f"\n异常详情:")
        for i, anomaly in enumerate(anomalies, 1):
            print(f"  [{i}] {anomaly.type.value} ({anomaly.severity})")
            print(f"      {anomaly.description}")
            if len(anomaly.affected_nodes) <= 5:
                print(f"      影响节点: {', '.join(anomaly.affected_nodes)}")
            else:
                print(f"      影响节点数: {len(anomaly.affected_nodes)}")

    # 保存报告
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump({
                'report_info': {
                    'tool': 'EMR DNA Lineage Tracker - Anomaly Detector',
                    'version': '1.0.0',
                },
                'summary': summary,
                'config': {
                    'max_family_size': config.max_family_size,
                    'max_depth': config.max_depth,
                    'max_generation': config.max_generation,
                    'suspicious_similarity': config.suspicious_similarity,
                    'rapid_replication_threshold': config.rapid_replication_threshold,
                },
            }, f, ensure_ascii=False, indent=2)
        print(f"\n异常报告已保存: {args.output}")


if __name__ == '__main__':
    anomaly_detector_main()