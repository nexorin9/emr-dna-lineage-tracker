/**
 * 血缘树类型定义
 */

/**
 * 家族树节点（支持多父节点）
 */
export interface FamilyNode {
  id: string;
  text: string;
  children: string[];
  parent: string | null;  // 保留单个parent以保持向后兼容
  parents: string[];  // 多父节点支持（多源复制）
  similarity_score: number;
  depth: number;
  generation: number;
  metadata: Record<string, unknown>;
  // 多层级血缘相关字段
  dilution_score: number;  // 稀释度（经过多代复制后的相似度衰减）
  is_merge_point: boolean;  // 是否为血缘合并点（两个家族融合的情况）
}

/**
 * 家族树结构
 */
export interface FamilyTree {
  nodes: Record<string, FamilyNode>;
  num_nodes: number;
  num_families: number;
  max_depth: number;
  max_generation: number;
}

/**
 * 血缘树统计信息
 */
export interface TreeStatistics {
  num_nodes: number;
  num_families: number;
  max_depth: number;
  max_generation: number;
  family_sizes: Record<string, number>;
  suspicious_chains: SuspiciousChain[];
  merge_points: MergePoint[];
  multi_level_stats: MultiLevelStats;
}

/**
 * 血缘合并点
 */
export interface MergePoint {
  node_id: string;
  parents: string[];
  parent_details: { id: string; similarity: number }[];
  children_count: number;
  depth: number;
  generation: number;
}

/**
 * 多层级血缘统计
 */
export interface MultiLevelStats {
  nodes_with_multiple_parents: number;
  total_merge_points: number;
  max_dilution_score: number;
  min_dilution_score: number;
}

/**
 * 可疑复制链
 */
export interface SuspiciousChain {
  chain: string[];
  length: number;
  avg_similarity: number;
}

/**
 * 血缘分析配置
 */
export interface AnalyzeConfig {
  input: string;
  method: 'tfidf' | 'sentence-bert';
  threshold: number;
  output: string;
  batchSize?: number;
  parallel?: boolean;
}

/**
 * 可视化配置
 */
export interface VisualizeConfig {
  tree: string;
  format: 'text' | 'html' | 'json';
  output: string;
}

/**
 * 导出配置
 */
export interface ExportConfig {
  tree: string;
  format: 'json' | 'csv' | 'markdown';
  output: string;
}

/**
 * 全局 CLI 配置
 */
export interface GlobalOptions {
  config?: string;
  verbose: boolean;
  quiet: boolean;
  logFile?: string;
}

/**
 * Python 模块执行结果
 */
export interface PythonResult {
  success: boolean;
  output?: string;
  error?: string;
}

/**
 * 血缘报告摘要
 */
export interface LineageSummary {
  totalRecords: number;
  numFamilies: number;
  maxDepth: number;
  maxGeneration: number;
  suspiciousChains: SuspiciousChain[];
}

/**
 * 溯源结果
 */
export interface LineageTraceResult {
  nodeId: string;
  ancestors: string[];
  descendants: string[];
  depth: number;
  qualityScore: number;
}
