/**
 * Export 命令 - 导出分析结果
 */

import * as path from 'path';
import * as fs from 'fs';
import { Command } from 'commander';
import { FamilyTree, FamilyNode } from '../types';
import { fileExists, readJsonFile, writeTextFile, ensureDir } from '../utils';

/**
 * 验证血缘树文件
 */
function validateTreeFile(treePath: string): FamilyTree | null {
  if (!fileExists(treePath)) {
    console.error(`\n错误: 血缘树文件不存在: ${treePath}`);
    return null;
  }

  try {
    const tree = readJsonFile<FamilyTree>(treePath);

    // 验证必需字段
    if (!tree.nodes || typeof tree.nodes !== 'object') {
      console.error('\n错误: 血缘树文件格式无效，缺少 nodes 字段');
      return null;
    }

    return tree;
  } catch (error) {
    console.error(`\n错误: 无法读取血缘树文件: ${error}`);
    return null;
  }
}

/**
 * 验证导出格式
 */
function validateFormat(format: string): 'json' | 'csv' | 'markdown' {
  const lowerFormat = format.toLowerCase();
  if (lowerFormat === 'json') {
    return 'json';
  } else if (lowerFormat === 'csv') {
    return 'csv';
  } else if (lowerFormat === 'markdown' || lowerFormat === 'md') {
    return 'markdown';
  } else {
    console.error(`\n错误: 不支持的格式: ${format}`);
    console.error('支持的格式: json, csv, markdown');
    process.exit(1);
  }
}

/**
 * 导出为 JSON 格式（完整血缘结构）
 */
function exportAsJson(tree: FamilyTree): string {
  return JSON.stringify(tree, null, 2);
}

/**
 * 导出为 CSV 格式（血缘关系对列表）
 */
function exportAsCsv(tree: FamilyTree): string {
  const lines: string[] = [];

  // 表头
  lines.push('child_id,parent_id,similarity_score,generation,depth,text_preview');

  // 遍历所有节点，输出关系对
  for (const [nodeId, node] of Object.entries(tree.nodes)) {
    const parentId = node.parent || '';
    const similarityScore = node.similarity_score.toFixed(4);
    const generation = node.generation;
    const depth = node.depth;

    // 文本预览（截断并转义CSV特殊字符）
    let textPreview = '';
    if (node.text) {
      textPreview = node.text.substring(0, 100).replace(/"/g, '""').replace(/\n/g, ' ');
      if (node.text.length > 100) {
        textPreview += '...';
      }
    }

    // CSV行：如果文本包含逗号、引号或换行，需要用双引号包裹
    if (textPreview.includes(',') || textPreview.includes('"') || textPreview.includes('\n')) {
      textPreview = `"${textPreview}"`;
    }

    lines.push(`${nodeId},${parentId},${similarityScore},${generation},${depth},${textPreview}`);
  }

  return lines.join('\n');
}

/**
 * 导出为 Markdown 格式（血缘报告）
 */
function exportAsMarkdown(tree: FamilyTree): string {
  const lines: string[] = [];

  // 标题
  lines.push('# 病历DNA血缘分析报告');
  lines.push('');
  lines.push(`**生成时间**: ${new Date().toLocaleString('zh-CN')}`);
  lines.push('');

  // 统计摘要
  lines.push('## 统计摘要');
  lines.push('');
  lines.push('| 指标 | 值 |');
  lines.push('|------|-----|');
  lines.push(`| 病历总数 | ${tree.num_nodes} |`);
  lines.push(`| 家族数量 | ${tree.num_families} |`);
  lines.push(`| 最大深度 | ${tree.max_depth} |`);
  lines.push(`| 最大代数 | ${tree.max_generation} |`);
  lines.push('');

  // 构建父子关系映射
  const childrenMap: Record<string, string[]> = {};
  for (const nodeId of Object.keys(tree.nodes)) {
    childrenMap[nodeId] = [];
  }
  for (const [nodeId, node] of Object.entries(tree.nodes)) {
    if (node.parent && childrenMap[node.parent]) {
      childrenMap[node.parent].push(nodeId);
    }
  }

  // 找到所有根节点
  const roots: Array<{ id: string; node: FamilyNode }> = [];
  for (const [nodeId, node] of Object.entries(tree.nodes)) {
    if (node.parent === null) {
      roots.push({ id: nodeId, node });
    }
  }

  // 家族详情
  lines.push('## 家族详情');
  lines.push('');

  roots.forEach((rootInfo, familyIndex) => {
    const { id: rootId, node: root } = rootInfo;
    const children = childrenMap[rootId] || [];

    lines.push(`### 家族 ${familyIndex + 1}: ${rootId}`);
    lines.push('');
    lines.push(`- **祖先节点**: ${rootId}`);
    lines.push(`- **家族规模**: ${1 + children.length} 个病历`);
    lines.push(`- **代数**: 第 ${root.generation} 代`);
    lines.push('');

    // 祖先信息
    lines.push('#### 祖先节点');
    lines.push('');
    lines.push(`| 字段 | 值 |`);
    lines.push(`|------|-----|`);
    lines.push(`| ID | ${rootId} |`);
    lines.push(`| 代数 | 第 ${root.generation} 代 |`);
    lines.push(`| 深度 | ${root.depth} |`);
    if (root.text) {
      const textPreview = root.text.length > 200 ? root.text.substring(0, 200) + '...' : root.text;
      lines.push(`| 文本预览 | ${textPreview} |`);
    }
    lines.push('');

    // 子孙节点
    if (children.length > 0) {
      lines.push('#### 子孙节点');
      lines.push('');
      lines.push('| 节点ID | 父节点 | 相似度 | 代数 | 深度 |');
      lines.push('|--------|--------|--------|------|------|');

      children.forEach((childId) => {
        const child = tree.nodes[childId];
        const parentDisplay = child.parent || '-';
        const similarityDisplay = child.parent !== null ? `${(child.similarity_score * 100).toFixed(1)}%` : '-';
        lines.push(`| ${childId} | ${parentDisplay} | ${similarityDisplay} | 第 ${child.generation} 代 | ${child.depth} |`);
      });
      lines.push('');
    }
  });

  // 血缘关系完整列表
  lines.push('## 血缘关系完整列表');
  lines.push('');
  lines.push('| 子节点 | 父节点 | 相似度 | 代数 |');
  lines.push('|--------|--------|--------|------|');

  for (const [nodeId, node] of Object.entries(tree.nodes)) {
    if (node.parent !== null) {
      const similarityDisplay = `${(node.similarity_score * 100).toFixed(1)}%`;
      lines.push(`| ${nodeId} | ${node.parent} | ${similarityDisplay} | 第 ${node.generation} 代 |`);
    }
  }
  lines.push('');

  // 可疑复制链检测
  const suspiciousChains: Array<{ chain: string[]; length: number; avgSimilarity: number }> = [];

  for (const [nodeId, node] of Object.entries(tree.nodes)) {
    if (node.parent && node.similarity_score >= 0.95) {
      // 追踪完整链
      const chain: string[] = [];
      let currentId: string | null = nodeId;
      let totalSim = 0;
      let count = 0;

      while (currentId) {
        const current: FamilyNode | undefined = tree.nodes[currentId];
        if (!current) break;
        chain.unshift(currentId);
        if (current.parent) {
          totalSim += current.similarity_score;
          count++;
        }
        currentId = current.parent;
      }

      if (chain.length >= 3 && count > 0) {
        suspiciousChains.push({
          chain,
          length: chain.length,
          avgSimilarity: totalSim / count
        });
      }
    }
  }

  if (suspiciousChains.length > 0) {
    lines.push('## ⚠️ 可疑复制链');
    lines.push('');
    lines.push('以下链条存在高度相似（≥95%）的病历，可能存在批量复制行为：');
    lines.push('');

    suspiciousChains.sort((a, b) => b.avgSimilarity - a.avgSimilarity);

    suspiciousChains.forEach((chainInfo, index) => {
      lines.push(`${index + 1}. **链长度**: ${chainInfo.length} 代，**平均相似度**: ${(chainInfo.avgSimilarity * 100).toFixed(1)}%`);
      lines.push(`   - 路径: ${chainInfo.chain.join(' → ')}`);
      lines.push('');
    });
  }

  // 页脚
  lines.push('---');
  lines.push('');
  lines.push('*本报告由病历DNA血缘追踪器自动生成*');

  return lines.join('\n');
}

/**
 * 创建 export 命令
 */
export function createExportCommand(): Command {
  const command = new Command('export');

  command
    .description('导出分析结果（支持 JSON、CSV、Markdown 格式）')
    .option('-t, --tree <path>', '血缘树 JSON 文件路径', 'reports/family_tree.json')
    .option('-f, --format <format>', '导出格式 (json, csv, markdown)', 'json')
    .option('-o, --output <path>', '输出文件路径', 'reports/export.json')
    .action(async (options) => {
      console.log('\n========================================');
      console.log('   病历DNA血缘追踪器 - 导出工具');
      console.log('========================================\n');

      // 解析路径
      const treePath = path.resolve(options.tree);
      const outputPath = path.resolve(options.output);

      console.log(`血缘树文件: ${treePath}`);
      console.log(`导出格式: ${options.format}`);
      console.log(`输出文件: ${outputPath}`);
      console.log('');

      // 验证格式
      const format = validateFormat(options.format);

      // 加载血缘树
      const tree = validateTreeFile(treePath);
      if (!tree) {
        process.exit(1);
      }

      // 统计信息
      console.log('血缘树统计:');
      console.log(`  - 病历总数: ${tree.num_nodes}`);
      console.log(`  - 家族数量: ${tree.num_families}`);
      console.log(`  - 最大深度: ${tree.max_depth}`);
      console.log(`  - 最大代数: ${tree.max_generation}`);
      console.log('');

      // 生成导出内容
      let exportContent: string;
      let extension: string;

      try {
        switch (format) {
          case 'json':
            exportContent = exportAsJson(tree);
            extension = '.json';
            break;
          case 'csv':
            exportContent = exportAsCsv(tree);
            extension = '.csv';
            break;
          case 'markdown':
            exportContent = exportAsMarkdown(tree);
            extension = '.md';
            break;
          default:
            console.error(`\n错误: 不支持的格式: ${format}`);
            process.exit(1);
        }

        // 如果输出路径没有扩展名，自动添加
        let finalOutputPath = outputPath;
        const outputExt = path.extname(outputPath).toLowerCase();
        if (!outputExt || (format === 'json' && outputExt !== '.json') ||
            (format === 'csv' && outputExt !== '.csv') ||
            (format === 'markdown' && outputExt !== '.md')) {
          // 移除现有扩展名并添加正确扩展名
          const basePath = outputPath.replace(/\.[^/.]+$/, '');
          finalOutputPath = basePath + extension;
        }

        // 确保输出目录存在
        const outputDir = path.dirname(finalOutputPath);
        if (outputDir) {
          ensureDir(outputDir);
        }

        // 写入文件
        writeTextFile(finalOutputPath, exportContent);

        console.log(`✓ 导出成功!`);
        console.log(`  输出文件: ${finalOutputPath}`);
        console.log('');

        // 显示格式特定提示
        if (format === 'csv') {
          console.log('  提示: CSV 文件包含所有血缘关系对，每行表示一个子节点及其父节点');
        } else if (format === 'markdown') {
          console.log('  提示: Markdown 报告包含统计摘要、家族详情和可疑复制链');
        }

        console.log('\n========================================\n');

      } catch (error) {
        console.error('\n✗ 导出失败:', error);
        process.exit(1);
      }
    });

  return command;
}

export default createExportCommand;
