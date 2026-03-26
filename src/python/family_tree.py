"""
病历家族树构建模块
基于相似度矩阵构建病历血缘关系树
"""

import json
import pickle
import argparse
import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Set, Tuple
from dataclasses import dataclass, field, asdict
from collections import defaultdict

# 添加当前目录到路径以支持模块导入
_current_dir = os.path.dirname(os.path.abspath(__file__))
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)

import numpy as np
import networkx as nx


@dataclass
class FamilyNode:
    """家族树节点类（支持多父节点）"""
    id: str
    text: str = ""
    children: List[str] = field(default_factory=list)
    parent: Optional[str] = None  # 保留单个parent以保持向后兼容
    parents: List[str] = field(default_factory=list)  # 多父节点支持（多源复制）
    similarity_score: float = 0.0
    depth: int = 0
    generation: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    # 多层级血缘相关字段
    dilution_score: float = 1.0  # 稀释度（经过多代复制后的相似度衰减）
    is_merge_point: bool = False  # 是否为血缘合并点（两个家族融合的情况）

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FamilyNode":
        """从字典创建"""
        return cls(
            id=data['id'],
            text=data.get('text', ''),
            children=data.get('children', []),
            parent=data.get('parent'),
            parents=data.get('parents', []),
            similarity_score=data.get('similarity_score', 0.0),
            depth=data.get('depth', 0),
            generation=data.get('generation', 0),
            metadata=data.get('metadata', {}),
            dilution_score=data.get('dilution_score', 1.0),
            is_merge_point=data.get('is_merge_point', False)
        )

    def add_parent(self, parent_id: str, similarity: float = 0.0) -> None:
        """添加多父节点（用于多源复制场景）"""
        if parent_id not in self.parents:
            self.parents.append(parent_id)
        # 同时更新单个parent字段（使用相似度最高的父节点）
        if self.parent is None or similarity > self.similarity_score:
            self.parent = parent_id
            self.similarity_score = similarity

    def get_all_parents(self) -> List[str]:
        """获取所有父节点"""
        return self.parents if self.parents else ([self.parent] if self.parent else [])


class BaseTreeBuilder:
    """家族树构建器基类"""

    def build(self, similarity_matrix: np.ndarray, record_ids: List[str]) -> Dict[str, FamilyNode]:
        """构建家族树

        Args:
            similarity_matrix: 相似度矩阵
            record_ids: 记录ID列表

        Returns:
            节点字典，key为record_id
        """
        raise NotImplementedError


class HierarchicalClustering(BaseTreeBuilder):
    """层次聚类构建算法（性能优化版）"""

    def __init__(self, threshold: float = 0.8):
        """
        Args:
            threshold: 相似度阈值，高于此值认为是同一家族
        """
        self.threshold = threshold

    def build(self, similarity_matrix: np.ndarray, record_ids: List[str]) -> Dict[str, FamilyNode]:
        """基于层次聚类构建家族树（带缓存优化）

        使用自底向上的凝聚层次聚类算法：
        1. 将每个病历作为独立的簇
        2. 找到最相似的两个簇合并
        3. 重复直到没有超过阈值的簇对

        性能优化：
        - 使用 numpy 向量化操作替代部分循环
        - 使用缓存避免重复计算簇间相似度
        - 限制搜索空间，只在相邻簇间查找

        Args:
            similarity_matrix: 相似度矩阵
            record_ids: 记录ID列表

        Returns:
            节点字典
        """
        n = len(record_ids)
        nodes: Dict[str, FamilyNode] = {}

        # 初始化：每个病历作为一个簇
        clusters: Dict[int, Set[int]] = {i: {i} for i in range(n)}

        # 创建节点
        for i, record_id in enumerate(record_ids):
            nodes[record_id] = FamilyNode(id=record_id)

        # 性能优化：预计算所有簇间相似度（只计算一次）
        # cluster_similarity_cache[(i,j)] = max similarity between cluster i and j
        cluster_similarity_cache: Dict[Tuple[int, int], float] = {}

        # 初始化：计算所有单元素簇对的相似度
        for i in range(n):
            for j in range(i + 1, n):
                cluster_similarity_cache[(i, j)] = float(similarity_matrix[i][j])
                cluster_similarity_cache[(j, i)] = cluster_similarity_cache[(i, j)]

        # 迭代合并相似的簇
        merged_pairs: Set[Tuple[int, int]] = set()
        active_clusters = set(range(n))

        while True:
            max_sim = self.threshold
            merge_pair: Optional[Tuple[int, int]] = None

            # 找到最相似的簇对（使用缓存优化）
            for i in active_clusters:
                for j in active_clusters:
                    if i >= j:
                        continue
                    if (i, j) in merged_pairs:
                        continue

                    # 从缓存获取相似度（如果簇已合并，需要重新计算）
                    cache_key = (i, j)
                    if cache_key in cluster_similarity_cache:
                        sim = cluster_similarity_cache[cache_key]
                    else:
                        # 簇已变化，需要重新计算
                        sim = self._compute_cluster_similarity(
                            clusters[i], clusters[j], similarity_matrix
                        )
                        cluster_similarity_cache[cache_key] = sim

                    if sim > max_sim:
                        max_sim = sim
                        merge_pair = (i, j)

            if merge_pair is None:
                break

            i, j = merge_pair
            merged_pairs.add(merge_pair)

            # 合并簇
            new_cluster_id = max(clusters.keys()) + 1
            clusters[new_cluster_id] = clusters[i] | clusters[j]
            active_clusters.add(new_cluster_id)

            # 更新缓存：计算新簇与其他活跃簇的相似度
            for k in active_clusters:
                if k != new_cluster_id and (k, new_cluster_id) not in cluster_similarity_cache:
                    sim = self._compute_cluster_similarity(
                        clusters[new_cluster_id], clusters[k], similarity_matrix
                    )
                    cluster_similarity_cache[(new_cluster_id, k)] = sim
                    cluster_similarity_cache[(k, new_cluster_id)] = sim

            # 删除旧的簇
            del clusters[i]
            del clusters[j]
            active_clusters.discard(i)
            active_clusters.discard(j)

            # 更新家族关系：选择相似度最高的作为父子关系
            members = list(clusters[new_cluster_id])
            if len(members) > 1:
                # 找到新簇中与其他成员相似度最高的作为中心
                member_sims = [(m, similarity_matrix[m].sum()) for m in members]
                best_parent = max(member_sims, key=lambda x: x[1])[0]

                for m in members:
                    if m != best_parent:
                        parent_id = record_ids[best_parent]
                        child_id = record_ids[m]
                        sim_score = float(similarity_matrix[best_parent][m])
                        nodes[child_id].add_parent(parent_id, sim_score)
                        nodes[parent_id].children.append(child_id)
                        nodes[child_id].depth = max(nodes[child_id].depth, nodes[parent_id].depth + 1)
                        # 计算稀释度（经过多代复制后的相似度衰减）
                        nodes[child_id].dilution_score = nodes[parent_id].dilution_score * sim_score

        # 计算generation（基于树的深度）
        self._compute_generations(nodes, record_ids)

        return nodes

    def _compute_cluster_similarity(
        self,
        cluster_i: Set[int],
        cluster_j: Set[int],
        similarity_matrix: np.ndarray
    ) -> float:
        """计算两个簇之间的相似度（使用最大连接相似度）"""
        max_sim = 0.0
        for mi in cluster_i:
            row = similarity_matrix[mi]
            for mj in cluster_j:
                sim = row[mj]
                if sim > max_sim:
                    max_sim = sim
        return max_sim

    def _find_new_center(self, cluster: Set[int], similarity_matrix: np.ndarray) -> int:
        """找到簇的中心节点（与其他节点平均相似度最高的）"""
        members = list(cluster)
        if len(members) == 1:
            return members[0]

        center = members[0]
        max_avg_sim = 0.0

        for m in members:
            avg_sim = sum(similarity_matrix[m][other] for other in members if other != m) / (len(members) - 1)
            if avg_sim > max_avg_sim:
                max_avg_sim = avg_sim
                center = m

        return center

    def _compute_generations(self, nodes: Dict[str, FamilyNode], record_ids: List[str]) -> None:
        """计算每棵树的代数"""
        # 找出所有根节点（没有parent的节点）
        roots = [node_id for node_id, node in nodes.items() if node.parent is None]

        for root_id in roots:
            self._assign_generation(nodes, root_id, 0)

    def _assign_generation(self, nodes: Dict[str, FamilyNode], node_id: str, generation: int) -> None:
        """递归分配代数"""
        if node_id in nodes:
            nodes[node_id].generation = max(nodes[node_id].generation, generation)
            for child_id in nodes[node_id].children:
                self._assign_generation(nodes, child_id, generation + 1)


class GreedyTreeBuilder(BaseTreeBuilder):
    """贪心家族树构建算法

    每次选择最相似的未分配病历作为子节点
    """

    def __init__(self, threshold: float = 0.8):
        """
        Args:
            threshold: 相似度阈值，高于此值建立父子关系
        """
        self.threshold = threshold

    def build(self, similarity_matrix: np.ndarray, record_ids: List[str]) -> Dict[str, FamilyNode]:
        """基于贪心算法构建家族树

        策略：
        1. 选择与其他病历平均相似度最高的病历作为根
        2. 对于每个未分配的病历，选择与其最相似的已分配病历作为父节点
        3. 重复直到所有病历都被分配

        Args:
            similarity_matrix: 相似度矩阵
            record_ids: 记录ID列表

        Returns:
            节点字典
        """
        n = len(record_ids)
        nodes: Dict[str, FamilyNode] = {}

        # 创建所有节点
        for i, record_id in enumerate(record_ids):
            nodes[record_id] = FamilyNode(id=record_id)

        # 计算每个节点的平均相似度
        avg_similarities = similarity_matrix.mean(axis=1)

        # 选择平均相似度最高的作为根节点
        root_idx = int(np.argmax(avg_similarities))
        root_id = record_ids[root_idx]
        nodes[root_id].depth = 0
        nodes[root_id].generation = 0

        # 记录已分配的节点
        assigned: Set[int] = {root_idx}
        # 待分配的节点队列
        unassigned: Set[int] = set(range(n)) - assigned

        while unassigned:
            best_parent_idx = -1
            best_child_idx = -1
            best_similarity = self.threshold

            # 对于每个未分配节点，找到已分配的最相似节点
            for child_idx in unassigned:
                for parent_idx in assigned:
                    sim = similarity_matrix[child_idx][parent_idx]
                    if sim > best_similarity:
                        best_similarity = sim
                        best_parent_idx = parent_idx
                        best_child_idx = child_idx

            if best_parent_idx == -1:
                # 没有超过阈值的相似对，将剩余节点作为独立根
                for remaining_idx in unassigned:
                    remaining_id = record_ids[remaining_idx]
                    nodes[remaining_id].depth = 0
                    nodes[remaining_id].generation = max(
                        n.generation for n in nodes.values()
                    ) + 1 if assigned else 0
                    assigned.add(remaining_idx)
                break

            # 建立父子关系
            parent_id = record_ids[best_parent_idx]
            child_id = record_ids[best_child_idx]

            nodes[child_id].add_parent(parent_id, float(best_similarity))
            nodes[child_id].depth = nodes[parent_id].depth + 1
            nodes[child_id].generation = nodes[parent_id].generation + 1
            # 计算稀释度
            nodes[child_id].dilution_score = nodes[parent_id].dilution_score * float(best_similarity)

            # 如果父节点已经有子节点，需要更新子节点的generation
            self._update_children_generation(nodes, child_id, nodes[child_id].generation)

            assigned.add(best_child_idx)
            unassigned.remove(best_child_idx)

        return nodes

    def _update_children_generation(self, nodes: Dict[str, FamilyNode], node_id: str, generation: int) -> None:
        """递归更新子节点的代数"""
        for child_id in nodes[node_id].children:
            nodes[child_id].generation = generation + 1
            self._update_children_generation(nodes, child_id, nodes[child_id].generation)


class MinimumSpanningTree(BaseTreeBuilder):
    """最小生成树构建算法"""

    def __init__(self, threshold: float = 0.0, similarity_as_weight: bool = True):
        """
        Args:
            threshold: 相似度阈值，低于此值的边不加入
            similarity_as_weight: True=相似度作为边权重（高=优先），False=距离作为权重
        """
        self.threshold = threshold
        self.similarity_as_weight = similarity_as_weight

    def build(self, similarity_matrix: np.ndarray, record_ids: List[str]) -> Dict[str, FamilyNode]:
        """基于最小生成树构建家族树

        使用NetworkX的MST算法，确保所有节点连通且总权重最大

        Args:
            similarity_matrix: 相似度矩阵
            record_ids: 记录ID列表

        Returns:
            节点字典
        """
        n = len(record_ids)
        nodes: Dict[str, FamilyNode] = {}

        # 创建所有节点
        for i, record_id in enumerate(record_ids):
            nodes[record_id] = FamilyNode(id=record_id)

        # 构建加权图
        G = nx.Graph()
        for i in range(n):
            for j in range(i + 1, n):
                sim = float(similarity_matrix[i][j])
                if sim >= self.threshold:
                    if self.similarity_as_weight:
                        # 相似度越高权重越大
                        weight = sim
                    else:
                        # 相似度越低距离越小（优先选择）
                        weight = 1.0 - sim
                    G.add_edge(record_ids[i], record_ids[j], weight=weight, similarity=sim)

        if len(G.nodes) == 0:
            return nodes

        # 计算最大生成树（最大化总权重）
        # NetworkX的minimum_spanning_tree是最小化，对于最大化取负权重
        if self.similarity_as_weight:
            G_neg = G.copy()
            for u, v, data in G_neg.edges(data=True):
                data['neg_weight'] = -data['weight']
            mst = nx.maximum_spanning_tree(G_neg, weight='neg_weight')
        else:
            mst = nx.minimum_spanning_tree(G, weight='weight')

        # 从MST构建树结构
        # 统计每个节点的连接数
        degree = dict(mst.degree())

        # 找根节点（度为1的节点，或选择与其他节点平均相似度最高的）
        if len(mst.nodes) > 1:
            root = max(mst.nodes(), key=lambda x: sum(similarity_matrix[record_ids.index(x)][record_ids.index(y)]
                                                        for y in mst.nodes() if y != x) / (len(mst.nodes()) - 1) if len(mst.nodes()) > 1 else 0)
        else:
            root = list(mst.nodes())[0]

        nodes[root].depth = 0
        nodes[root].generation = 0

        # BFS建立父子关系
        visited = {root}
        queue = [root]

        while queue:
            current = queue.pop(0)
            for neighbor in mst.neighbors(current):
                if neighbor not in visited:
                    visited.add(neighbor)
                    sim_score = float(
                        similarity_matrix[record_ids.index(current)][record_ids.index(neighbor)]
                    )
                    nodes[neighbor].add_parent(current, sim_score)
                    nodes[current].children.append(neighbor)
                    nodes[neighbor].depth = nodes[current].depth + 1
                    nodes[neighbor].generation = nodes[current].generation + 1
                    # 计算稀释度
                    nodes[neighbor].dilution_score = nodes[current].dilution_score * sim_score
                    queue.append(neighbor)

        # 处理未连接的孤立节点
        for i, record_id in enumerate(record_ids):
            if record_id not in visited:
                nodes[record_id].depth = 0
                nodes[record_id].generation = max(
                    n.generation for n in nodes.values()
                ) + 1 if nodes else 0

        return nodes


class TreeBuilderFactory:
    """家族树构建器工厂类"""

    _builders = {
        'hierarchical': HierarchicalClustering,
        'greedy': GreedyTreeBuilder,
        'mst': MinimumSpanningTree,
        'min spanning tree': MinimumSpanningTree,
    }

    @classmethod
    def create(cls, method: str, **kwargs) -> BaseTreeBuilder:
        """创建家族树构建器实例"""
        method_lower = method.lower()
        if method_lower not in cls._builders:
            available = ', '.join(cls._builders.keys())
            raise ValueError(f"Unknown tree building method: {method}. Available: {available}")

        return cls._builders[method_lower](**kwargs)

    @classmethod
    def available_methods(cls) -> List[str]:
        """返回所有可用的构建方法"""
        return list(cls._builders.keys())


def load_similarity_matrix(input_path: str) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
    """加载相似度矩阵

    Args:
        input_path: 相似度矩阵文件路径 (.pkl)

    Returns:
        (similarity_matrix, record_ids, metadata) 元组
    """
    with open(input_path, 'rb') as f:
        data = pickle.load(f)

    matrix = np.array(data['matrix'])
    record_ids = data.get('record_ids', [f'record_{i}' for i in range(len(matrix))])
    metadata = data.get('metadata', {})

    return matrix, record_ids, metadata


def build_family_tree(
    similarity_matrix: np.ndarray,
    record_ids: List[str],
    method: str = 'greedy',
    threshold: float = 0.8
) -> Dict[str, FamilyNode]:
    """构建家族树

    Args:
        similarity_matrix: 相似度矩阵
        record_ids: 记录ID列表
        method: 构建方法 (hierarchical, greedy, mst)
        threshold: 相似度阈值

    Returns:
        节点字典
    """
    builder = TreeBuilderFactory.create(method, threshold=threshold)
    return builder.build(similarity_matrix, record_ids)


def save_family_tree(
    nodes: Dict[str, FamilyNode],
    output_path: str
) -> Dict[str, Any]:
    """保存家族树

    Args:
        nodes: 节点字典
        output_path: 输出文件路径

    Returns:
        保存结果信息
    """
    tree_data = {
        'nodes': {node_id: node.to_dict() for node_id, node in nodes.items()},
        'num_nodes': len(nodes),
        'num_families': len([n for n in nodes.values() if n.parent is None]),
        'max_depth': max((n.depth for n in nodes.values()), default=0),
        'max_generation': max((n.generation for n in nodes.values()), default=0),
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(tree_data, f, ensure_ascii=False, indent=2)

    return tree_data


def get_tree_statistics(nodes: Dict[str, FamilyNode]) -> Dict[str, Any]:
    """获取家族树统计信息

    Args:
        nodes: 节点字典

    Returns:
        统计信息字典
    """
    num_nodes = len(nodes)
    num_roots = len([n for n in nodes.values() if n.parent is None])
    max_depth = max((n.depth for n in nodes.values()), default=0)
    max_generation = max((n.generation for n in nodes.values()), default=0)

    # 统计每个家族的规模
    family_sizes: Dict[str, int] = {}
    for node in nodes.values():
        if node.parent is None:
            family_id = node.id
            size = 1 + sum(1 for n in nodes.values() if _is_descendant(nodes, n.id, family_id))
            family_sizes[family_id] = size

    # 找出可疑的复制链（深度超过3代或高度相似的短链）
    suspicious_chains: List[Dict[str, Any]] = []
    for node in nodes.values():
        if node.parent is not None and node.similarity_score >= 0.95:
            chain = _trace_chain(nodes, node.id)
            if len(chain) >= 3:
                suspicious_chains.append({
                    'chain': chain,
                    'length': len(chain),
                    'avg_similarity': sum(
                        nodes[c].similarity_score for c in chain[1:]
                    ) / (len(chain) - 1) if len(chain) > 1 else 1.0
                })

    # 检测合并点
    merge_points = detect_merge_points(nodes)

    # 多层级血缘统计
    multi_level_stats: Dict[str, Any] = {
        'nodes_with_multiple_parents': len([n for n in nodes.values() if len(n.parents) > 1]),
        'total_merge_points': len(merge_points),
        'max_dilution_score': max((n.dilution_score for n in nodes.values()), default=1.0),
        'min_dilution_score': min((n.dilution_score for n in nodes.values()), default=1.0),
    }

    return {
        'num_nodes': num_nodes,
        'num_families': num_roots,
        'max_depth': max_depth,
        'max_generation': max_generation,
        'family_sizes': family_sizes,
        'suspicious_chains': suspicious_chains,
        'merge_points': merge_points,
        'multi_level_stats': multi_level_stats,
    }


def _is_descendant(nodes: Dict[str, FamilyNode], node_id: str, ancestor_id: str) -> bool:
    """检查node_id是否是ancestor_id的后代（支持多父节点）"""
    current = nodes.get(node_id)
    visited: Set[str] = set()
    while current:
        if current.id in visited:
            return False  # 防止循环引用
        visited.add(current.id)
        # 检查所有父节点
        for parent_id in current.get_all_parents():
            if parent_id == ancestor_id:
                return True
        # 移动到所有父节点继续查找
        found_next = False
        for parent_id in current.get_all_parents():
            next_node = nodes.get(parent_id)
            if next_node:
                current = next_node
                found_next = True
                break
        if not found_next:
            break
    return False


def _trace_chain(nodes: Dict[str, FamilyNode], node_id: str) -> List[str]:
    """追踪从根到该节点的完整链（支持多父节点，返回第一条完整路径）"""
    chain = []
    visited: Set[str] = set()

    def trace_recursive(current_id: str, path: List[str]) -> bool:
        if current_id in visited:
            return False
        if current_id in path:
            return False
        visited.add(current_id)
        path.append(current_id)

        current = nodes.get(current_id)
        if not current:
            return False

        parents = current.get_all_parents()
        if not parents:
            return True  # 到达根节点

        # 追溯第一个父节点
        return trace_recursive(parents[0], path)

    path: List[str] = []
    trace_recursive(node_id, path)
    return list(reversed(path))


def detect_merge_points(nodes: Dict[str, FamilyNode]) -> List[Dict[str, Any]]:
    """检测血缘合并点（两个家族融合的情况）

    当一个节点有多个父节点时，说明发生了家族合并。
    这种情况可能发生在：
    1. 多人协作编写同一份病历
    2. 病历内容被合并
    3. 系统导入导出过程中的数据融合

    Args:
        nodes: 节点字典

    Returns:
        合并点信息列表
    """
    merge_points: List[Dict[str, Any]] = []

    for node in nodes.values():
        # 检查是否有多父节点
        if len(node.parents) > 1:
            node.is_merge_point = True
            merge_points.append({
                'node_id': node.id,
                'parents': node.parents,
                'parent_details': [
                    {
                        'id': p_id,
                        'similarity': nodes[p_id].similarity_score if p_id in nodes else 0.0
                    }
                    for p_id in node.parents
                ],
                'children_count': len(node.children),
                'depth': node.depth,
                'generation': node.generation
            })

    return merge_points


def calculate_multi_level_lineage(nodes: Dict[str, FamilyNode], node_id: str) -> Dict[str, Any]:
    """计算多层级血缘路径

    追踪从该病历向前和向后的所有血缘关系路径。

    Args:
        nodes: 节点字典
        node_id: 病历ID

    Returns:
        多层级血缘信息
    """
    if node_id not in nodes:
        return {}

    node = nodes[node_id]
    result: Dict[str, Any] = {
        'node_id': node_id,
        'num_parents': len(node.parents),
        'parents': node.parents,
        'num_children': len(node.children),
        'children': node.children,
        'depth': node.depth,
        'generation': node.generation,
        'dilution_score': node.dilution_score,
        'is_merge_point': node.is_merge_point
    }

    # 追溯所有祖先路径
    ancestor_paths: List[List[str]] = []
    visited: Set[str] = set()

    def find_all_ancestor_paths(current_id: str, path: List[str]) -> None:
        if current_id in visited:
            return
        visited.add(current_id)
        path.append(current_id)

        current = nodes.get(current_id)
        if not current:
            return

        parents = current.get_all_parents()
        if not parents:
            ancestor_paths.append(list(path))
        else:
            for parent_id in parents:
                find_all_ancestor_paths(parent_id, list(path))

    find_all_ancestor_paths(node_id, [])
    result['ancestor_paths'] = ancestor_paths
    result['max_ancestor_depth'] = max((len(p) - 1 for p in ancestor_paths), default=0)

    # 追溯所有后代路径
    descendant_paths: List[List[str]] = []
    visited.clear()

    def find_all_descendant_paths(current_id: str, path: List[str]) -> None:
        if current_id in visited:
            return
        visited.add(current_id)
        path.append(current_id)

        current = nodes.get(current_id)
        if not current:
            return

        children = current.children
        if not children:
            descendant_paths.append(list(path))
        else:
            for child_id in children:
                find_all_descendant_paths(child_id, list(path))

    find_all_descendant_paths(node_id, [])
    result['descendant_paths'] = descendant_paths
    result['max_descendant_depth'] = max((len(p) - 1 for p in descendant_paths), default=0)

    return result


def calculate_lineage_dilution(
    nodes: Dict[str, FamilyNode],
    node_id: str,
    decay_rate: float = 0.05
) -> Dict[str, Any]:
    """计算血缘稀释度

    经过多代复制后，原始病历的影响会逐渐稀释。
    稀释度 = 初始相似度 * (1 - decay_rate)^代数

    Args:
        nodes: 节点字典
        node_id: 病历ID
        decay_rate: 每代稀释率（默认5%）

    Returns:
        稀释度分析结果
    """
    if node_id not in nodes:
        return {}

    node = nodes[node_id]
    result: Dict[str, Any] = {
        'node_id': node_id,
        'current_dilution_score': node.dilution_score,
        'generation': node.generation,
        'depth': node.depth
    }

    # 计算理论稀释度
    theoretical_dilution = (1 - decay_rate) ** node.generation
    result['theoretical_dilution'] = theoretical_dilution
    result['dilution_rate'] = decay_rate

    # 计算与原始的相似度衰减
    if node.similarity_score > 0:
        actual_vs_theoretical = node.dilution_score / theoretical_dilution if theoretical_dilution > 0 else 0
        result['actual_vs_theoretical_ratio'] = actual_vs_theoretical
    else:
        result['actual_vs_theoretical_ratio'] = 0

    # 分析各代稀释情况
    generation_dilution: Dict[int, float] = {}
    for n in nodes.values():
        if n.generation not in generation_dilution:
            generation_dilution[n.generation] = []
        generation_dilution[n.generation].append(n.dilution_score)

    result['generation_dilution_stats'] = {
        gen: {
            'avg': sum(vals) / len(vals) if vals else 0,
            'min': min(vals) if vals else 0,
            'max': max(vals) if vals else 0,
            'count': len(vals)
        }
        for gen, vals in generation_dilution.items()
    }

    return result


def update_tree_with_multi_level_features(
    nodes: Dict[str, FamilyNode],
    decay_rate: float = 0.05
) -> Dict[str, FamilyNode]:
    """更新整棵树，添加多层级血缘特征

    Args:
        nodes: 节点字典
        decay_rate: 稀释率

    Returns:
        更新后的节点字典
    """
    # 检测合并点
    detect_merge_points(nodes)

    # 更新稀释度
    for node in nodes.values():
        if node.generation > 0:
            node.dilution_score = (1 - decay_rate) ** node.generation

    # 重新计算每个节点相对于其所有父节点的稀释度
    for node in nodes.values():
        if node.parents:
            parent_dilutions = [nodes[p].dilution_score for p in node.parents if p in nodes]
            if parent_dilutions:
                node.dilution_score = max(parent_dilutions) * node.similarity_score

    return nodes


def family_tree_main():
    """CLI 主函数"""
    parser = argparse.ArgumentParser(description='病历家族树构建工具')
    parser.add_argument('--similarity', required=True, help='输入相似度矩阵文件路径 (.pkl)')
    parser.add_argument('--output', required=True, help='输出家族树文件路径 (.json)')
    parser.add_argument('--method', default='greedy',
                        choices=['hierarchical', 'greedy', 'mst'],
                        help='树构建方法')
    parser.add_argument('--threshold', type=float, default=0.8,
                        help='相似度阈值')

    args = parser.parse_args()

    # 加载相似度矩阵
    matrix, record_ids, metadata = load_similarity_matrix(args.similarity)

    print(f"加载相似度矩阵:")
    print(f"  - 记录数: {len(record_ids)}")
    print(f"  - 矩阵形状: {matrix.shape}")

    # 构建家族树
    nodes = build_family_tree(
        matrix,
        record_ids,
        method=args.method,
        threshold=args.threshold
    )

    # 保存家族树
    result = save_family_tree(nodes, args.output)

    # 输出统计信息
    stats = get_tree_statistics(nodes)

    print(f"\n家族树构建完成:")
    print(f"  - 方法: {args.method}")
    print(f"  - 家族数: {stats['num_families']}")
    print(f"  - 最大深度: {stats['max_depth']}")
    print(f"  - 最大代数: {stats['max_generation']}")
    print(f"  - 输出: {args.output}")

    if stats['suspicious_chains']:
        print(f"\n可疑复制链 (高相似度, 3代以上):")
        for chain_info in stats['suspicious_chains'][:5]:
            print(f"  - 链长度: {chain_info['length']}, 平均相似度: {chain_info['avg_similarity']:.4f}")
            print(f"    路径: {' -> '.join(chain_info['chain'])}")


if __name__ == '__main__':
    family_tree_main()