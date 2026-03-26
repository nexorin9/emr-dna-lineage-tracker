/**
 * Visualize 命令 - 生成血缘树可视化
 */

import * as path from 'path';
import * as fs from 'fs';
import { Command } from 'commander';
import { FamilyNode, FamilyTree } from '../types';
import { fileExists, readJsonFile, writeTextFile, ensureDir } from '../utils';

/**
 * ASCII 文本可视化 - 绘制树形结构（支持多父节点）
 */
function visualizeAsText(tree: FamilyTree): string {
  const lines: string[] = [];
  lines.push('═══════════════════════════════════════════════════════════════════════');
  lines.push('                        病历DNA血缘树 - 文本可视化');
  lines.push('═══════════════════════════════════════════════════════════════════════');
  lines.push('');

  // 统计信息
  lines.push(`病历总数: ${tree.num_nodes}`);
  lines.push(`家族数量: ${tree.num_families}`);
  lines.push(`最大深度: ${tree.max_depth}`);
  lines.push(`最大代数: ${tree.max_generation}`);

  // 多层级血缘统计
  let multiParentCount = 0;
  let mergePointCount = 0;
  for (const nodeId in tree.nodes) {
    const node = tree.nodes[nodeId];
    if (node.parents && node.parents.length > 1) {
      multiParentCount++;
      mergePointCount++;
    }
  }
  lines.push(`多父节点数: ${multiParentCount}`);
  lines.push(`合并点数: ${mergePointCount}`);
  lines.push('');
  lines.push('───────────────────────────────────────────────────────────────────────');

  // 从 parent 关系构建 children 映射
  const childrenMap: Record<string, string[]> = {};
  for (const nodeId in tree.nodes) {
    childrenMap[nodeId] = [];
  }
  for (const nodeId in tree.nodes) {
    const node = tree.nodes[nodeId];
    // 处理多父节点情况
    const parents = node.parents && node.parents.length > 0 ? node.parents : (node.parent ? [node.parent] : []);
    for (const parentId of parents) {
      if (childrenMap[parentId]) {
        childrenMap[parentId].push(nodeId);
      }
    }
  }

  // 找到所有根节点（没有父节点的节点）
  const roots: string[] = [];
  for (const nodeId in tree.nodes) {
    const node = tree.nodes[nodeId];
    const hasParents = node.parents && node.parents.length > 0;
    const hasSingleParent = node.parent !== null;
    if (!hasParents && !hasSingleParent) {
      roots.push(nodeId);
    }
  }

  // 递归绘制每个家族
  function drawNode(nodeId: string, prefix: string, isLast: boolean, isRoot: boolean): void {
    const node = tree.nodes[nodeId];
    const connector = isLast ? '└── ' : '├── ';
    const newPrefix = prefix + (isLast ? '    ' : '│   ');

    // 节点信息
    const parents = node.parents && node.parents.length > 0 ? node.parents : (node.parent ? [node.parent] : []);
    const simInfo = parents.length > 0
      ? ` [相似度: ${(node.similarity_score * 100).toFixed(1)}%]`
      : '';
    const genInfo = ` [第${node.generation}代]`;
    const depthInfo = ` (深度${node.depth})`;
    const multiParentInfo = node.parents && node.parents.length > 1
      ? ` [多源: ${node.parents.join(',')}]`
      : '';
    const mergeInfo = node.is_merge_point ? ' [合并点]' : '';
    const dilutionInfo = node.dilution_score < 1.0
      ? ` [稀释:${(node.dilution_score * 100).toFixed(1)}%]`
      : '';

    lines.push(`${prefix}${connector}${nodeId}${genInfo}${depthInfo}${simInfo}${multiParentInfo}${mergeInfo}${dilutionInfo}`);

    // 截断文本预览（过长文本）
    if (node.text && node.text.length > 50) {
      lines.push(`${newPrefix}    文本: ${node.text.substring(0, 50)}...`);
    }

    // 获取子节点（从构建的映射中获取）
    const children = childrenMap[nodeId] || [];
    children.forEach((childId, index) => {
      const isChildLast = index === children.length - 1;
      drawNode(childId, newPrefix, isChildLast, false);
    });
  }

  // 绘制每个家族
  roots.forEach((rootId, familyIndex) => {
    const root = tree.nodes[rootId];
    const children = childrenMap[rootId] || [];
    const familySize = 1 + children.length;

    lines.push('');
    lines.push(`【家族 ${familyIndex + 1}】 祖先: ${rootId} (${familySize} 个病历)`);
    lines.push('───────────────────────────────────────────────────────────────────────');

    children.forEach((childId, index) => {
      const isLast = index === children.length - 1;
      drawNode(childId, '', isLast, true);
    });

    // 如果根节点有文本也显示
    if (root.text && root.text.length > 50) {
      lines.push(`    祖先文本: ${root.text.substring(0, 50)}...`);
    }
  });

  // 合并点列表
  if (mergePointCount > 0) {
    lines.push('');
    lines.push('───────────────────────────────────────────────────────────────────────');
    lines.push('血缘合并点详情:');
    for (const nodeId in tree.nodes) {
      const node = tree.nodes[nodeId];
      if (node.parents && node.parents.length > 1) {
        lines.push(`  ${nodeId} <- [${node.parents.join(', ')}]`);
      }
    }
  }

  // 图例
  lines.push('');
  lines.push('───────────────────────────────────────────────────────────────────────');
  lines.push('图例:');
  lines.push('  ├──/└──  亲子关系');
  lines.push('  [第X代]      血缘代数');
  lines.push('  (深度X)      节点深度');
  lines.push('  [相似度:X%]  与父节点相似度');
  lines.push('  [多源:...]   多父节点（多源复制）');
  lines.push('  [合并点]     两个家族融合点');
  lines.push('  [稀释:X%]    血缘稀释度');
  lines.push('');
  lines.push('═══════════════════════════════════════════════════════════════════════');

  return lines.join('\n');
}

/**
 * JSON 格式化输出
 */
function visualizeAsJson(tree: FamilyTree): string {
  return JSON.stringify(tree, null, 2);
}

/**
 * 加载血缘树数据
 */
function loadFamilyTree(treePath: string): FamilyTree | null {
  if (!fileExists(treePath)) {
    console.error(`\n错误: 血缘树文件不存在: ${treePath}`);
    return null;
  }

  try {
    const tree = readJsonFile<FamilyTree>(treePath);
    return tree;
  } catch (error) {
    console.error(`\n错误: 无法读取血缘树文件: ${error}`);
    return null;
  }
}

/**
 * 验证格式参数
 */
function validateFormat(format: string): 'text' | 'html' | 'json' {
  const lowerFormat = format.toLowerCase();
  if (lowerFormat === 'text' || lowerFormat === 'txt') {
    return 'text';
  } else if (lowerFormat === 'html' || lowerFormat === 'web') {
    return 'html';
  } else if (lowerFormat === 'json') {
    return 'json';
  } else {
    console.error(`\n错误: 不支持的格式: ${format}`);
    console.error('支持的格式: text, html, json');
    process.exit(1);
  }
}

/**
 * 生成 HTML 可视化（支持多父节点）
 */
function generateHtmlVisualization(tree: FamilyTree, outputPath: string): void {
  // 创建 D3.js HTML 模板
  const htmlContent = `<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>病历DNA血缘树可视化</title>
    <script src="https://d3js.org/d3.v7.min.js"></script>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            min-height: 100vh;
            color: #eee;
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
        }
        header {
            text-align: center;
            padding: 30px 0;
            border-bottom: 2px solid rgba(255,255,255,0.1);
            margin-bottom: 30px;
        }
        h1 {
            font-size: 2.5em;
            color: #00d4ff;
            text-shadow: 0 0 20px rgba(0,212,255,0.5);
            margin-bottom: 10px;
        }
        .subtitle {
            color: #888;
            font-size: 1.1em;
        }
        .stats {
            display: flex;
            justify-content: center;
            gap: 40px;
            margin: 30px 0;
            flex-wrap: wrap;
        }
        .stat-item {
            background: rgba(255,255,255,0.05);
            border-radius: 12px;
            padding: 20px 30px;
            text-align: center;
            border: 1px solid rgba(255,255,255,0.1);
        }
        .stat-value {
            font-size: 2.5em;
            font-weight: bold;
            color: #00d4ff;
        }
        .stat-label {
            color: #888;
            margin-top: 5px;
        }
        #graph {
            background: rgba(0,0,0,0.3);
            border-radius: 12px;
            border: 1px solid rgba(255,255,255,0.1);
            margin-top: 30px;
        }
        .node {
            cursor: pointer;
        }
        .node circle {
            stroke: #fff;
            stroke-width: 2px;
            transition: all 0.3s;
        }
        .node:hover circle {
            stroke: #00d4ff;
            stroke-width: 3px;
            filter: drop-shadow(0 0 10px rgba(0,212,255,0.8));
        }
        .node text {
            font-size: 12px;
            fill: #fff;
            text-shadow: 0 0 5px rgba(0,0,0,0.8);
        }
        .link {
            stroke: rgba(255,255,255,0.3);
            stroke-width: 2px;
            fill: none;
        }
        .link.high-similarity {
            stroke: #ff6b6b;
            stroke-width: 3px;
        }
        .link.multi-parent {
            stroke: #9b59b6;
            stroke-width: 2px;
            stroke-dasharray: 5,5;
        }
        .tooltip {
            position: absolute;
            background: rgba(0,0,0,0.9);
            border: 1px solid rgba(255,255,255,0.2);
            border-radius: 8px;
            padding: 15px;
            max-width: 400px;
            font-size: 14px;
            pointer-events: none;
            opacity: 0;
            transition: opacity 0.3s;
            z-index: 1000;
        }
        .tooltip.visible {
            opacity: 1;
        }
        .tooltip h4 {
            color: #00d4ff;
            margin-bottom: 10px;
            font-size: 16px;
        }
        .tooltip p {
            margin: 5px 0;
            color: #ccc;
        }
        .tooltip .similarity {
            color: #ff6b6b;
            font-weight: bold;
        }
        .tooltip .multi-parent {
            color: #9b59b6;
            font-weight: bold;
        }
        .legend {
            margin-top: 20px;
            padding: 15px;
            background: rgba(255,255,255,0.05);
            border-radius: 8px;
            display: flex;
            gap: 30px;
            justify-content: center;
            flex-wrap: wrap;
        }
        .legend-item {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .legend-color {
            width: 20px;
            height: 20px;
            border-radius: 50%;
        }
        .legend-color.root { background: #ffd93d; }
        .legend-color.normal { background: #6bcb77; }
        .legend-color.suspicious { background: #ff6b6b; }
        .legend-color.merge { background: #9b59b6; }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🧬 病历DNA血缘树可视化</h1>
            <p class="subtitle">EMR DNA Lineage Tracker - Interactive Visualization</p>
        </header>

        <div class="stats">
            <div class="stat-item">
                <div class="stat-value">${tree.num_nodes}</div>
                <div class="stat-label">病历总数</div>
            </div>
            <div class="stat-item">
                <div class="stat-value">${tree.num_families}</div>
                <div class="stat-label">家族数量</div>
            </div>
            <div class="stat-item">
                <div class="stat-value">${tree.max_depth}</div>
                <div class="stat-label">最大深度</div>
            </div>
            <div class="stat-item">
                <div class="stat-value">${tree.max_generation}</div>
                <div class="stat-label">最大代数</div>
            </div>
        </div>

        <div id="graph"></div>

        <div class="legend">
            <div class="legend-item">
                <div class="legend-color root"></div>
                <span>祖先节点 (Root)</span>
            </div>
            <div class="legend-item">
                <div class="legend-color normal"></div>
                <span>普通节点</span>
            </div>
            <div class="legend-item">
                <div class="legend-color suspicious"></div>
                <span>高度相似 (≥95%)</span>
            </div>
            <div class="legend-item">
                <div class="legend-color merge"></div>
                <span>合并点 (多父节点)</span>
            </div>
        </div>
    </div>

    <div class="tooltip" id="tooltip"></div>

    <script>
        // 血缘树数据
        const treeData = ${JSON.stringify(tree)};

        // 转换为 D3 力导向图格式
        const nodes = Object.entries(treeData.nodes).map(([id, node]) => ({
            id: id,
            ...node
        }));

        const links = [];
        const multiParentLinks = [];
        for (const [id, node] of Object.entries(treeData.nodes)) {
            // 处理多父节点情况
            const parents = node.parents && node.parents.length > 0 ? node.parents : (node.parent ? [node.parent] : []);
            for (const parentId of parents) {
                const linkEntry = {
                    source: parentId,
                    target: id,
                    similarity: node.similarity_score,
                    isMultiParent: node.parents && node.parents.length > 1
                };
                if (node.parents && node.parents.length > 1) {
                    multiParentLinks.push(linkEntry);
                } else {
                    links.push(linkEntry);
                }
            }
        }
        // 合并所有链接
        const allLinks = [...links, ...multiParentLinks];

        // 画布尺寸
        const width = document.getElementById('graph').clientWidth || 1200;
        const height = 600;

        // 创建 SVG
        const svg = d3.select('#graph')
            .append('svg')
            .attr('width', width)
            .attr('height', height)
            .call(d3.zoom().on('zoom', (event) => {
                g.attr('transform', event.transform);
            }));

        const g = svg.append('g');

        // 力导向模拟
        const simulation = d3.forceSimulation(nodes)
            .force('link', d3.forceLink(allLinks).id(d => d.id).distance(150))
            .force('charge', d3.forceManyBody().strength(-500))
            .force('center', d3.forceCenter(width / 2, height / 2))
            .force('collision', d3.forceCollide().radius(60));

        // 绘制连线（普通链接）
        const link = g.selectAll('.link')
            .data(links)
            .enter()
            .append('line')
            .attr('class', d => d.similarity >= 0.95 ? 'link high-similarity' : 'link')
            .attr('stroke-opacity', d => 0.3 + d.similarity * 0.4);

        // 绘制多父节点连线
        const multiLink = g.selectAll('.link.multi-parent')
            .data(multiParentLinks)
            .enter()
            .append('line')
            .attr('class', 'link multi-parent')
            .attr('stroke-opacity', 0.6);

        // 绘制节点
        const node = g.selectAll('.node')
            .data(nodes)
            .enter()
            .append('g')
            .attr('class', 'node')
            .call(d3.drag()
                .on('start', dragstarted)
                .on('drag', dragged)
                .on('end', dragended));

        // 节点圆圈
        node.append('circle')
            .attr('r', d => {
                const hasNoParent = (!d.parents || d.parents.length === 0) && d.parent === null;
                const isMergePoint = d.parents && d.parents.length > 1;
                return hasNoParent ? 25 : (isMergePoint ? 22 : 18);
            })
            .attr('fill', d => {
                const hasNoParent = (!d.parents || d.parents.length === 0) && d.parent === null;
                const isMergePoint = d.parents && d.parents.length > 1;
                if (hasNoParent) return '#ffd93d'; // 根节点 - 黄色
                if (isMergePoint) return '#9b59b6'; // 合并点 - 紫色
                if (d.similarity_score >= 0.95) return '#ff6b6b'; // 高度相似 - 红色
                return '#6bcb77'; // 普通 - 绿色
            })
            .attr('opacity', 0.9);

        // 节点标签
        node.append('text')
            .attr('dy', 4)
            .attr('text-anchor', 'middle')
            .text(d => d.id.length > 12 ? d.id.substring(0, 10) + '...' : d.id)
            .style('font-size', d => {
                const hasNoParent = (!d.parents || d.parents.length === 0) && d.parent === null;
                return hasNoParent ? '14px' : '11px';
            });

        // 工具提示
        const tooltip = d3.select('#tooltip');

        node.on('mouseover', (event, d) => {
            const rect = event.target.getBoundingClientRect();
            const hasMultiParent = d.parents && d.parents.length > 1;
            const parents = d.parents && d.parents.length > 0 ? d.parents : (d.parent ? [d.parent] : []);

            tooltip
                .style('left', (rect.right + 10) + 'px')
                .style('top', (rect.top - 10) + 'px')
                .classed('visible', true)
                .html(\`
                    <h4>\${d.id}</h4>
                    <p><strong>代数:</strong> 第 \${d.generation} 代</p>
                    <p><strong>深度:</strong> \${d.depth}</p>
                    \${hasMultiParent ? \`<p class="multi-parent"><strong>多父节点:</strong> [\${d.parents.join(', ')}]</p>\` : ''}
                    \${parents.length > 0 && !hasMultiParent ? \`<p><strong>父节点:</strong> \${parents[0]}</p>\` : ''}
                    \${parents.length > 0 ? \`<p class="similarity"><strong>相似度:</strong> \${(d.similarity_score * 100).toFixed(1)}%</p>\` : ''}
                    \${d.dilution_score < 1 ? \`<p><strong>稀释度:</strong> \${(d.dilution_score * 100).toFixed(1)}%</p>\` : ''}
                    \${d.is_merge_point ? \`<p class="multi-parent"><strong>合并点:</strong> 是</p>\` : ''}
                    <p><strong>子节点数:</strong> \${d.children ? d.children.length : 0}</p>
                    \${d.text ? \`<p><strong>文本预览:</strong> \${d.text.substring(0, 100)}...</p>\` : ''}
                \`);
        }).on('mouseout', () => {
            tooltip.classed('visible', false);
        });

        // 更新位置
        simulation.on('tick', () => {
            link
                .attr('x1', d => d.source.x)
                .attr('y1', d => d.source.y)
                .attr('x2', d => d.target.x)
                .attr('y2', d => d.target.y);

            multiLink
                .attr('x1', d => d.source.x)
                .attr('y1', d => d.source.y)
                .attr('x2', d => d.target.x)
                .attr('y2', d => d.target.y);

            node.attr('transform', d => \`translate(\${d.x},\${d.y})\`);
        });

        // 拖拽函数
        function dragstarted(event, d) {
            if (!event.active) simulation.alphaTarget(0.3).restart();
            d.fx = d.x;
            d.fy = d.y;
        }

        function dragged(event, d) {
            d.fx = event.x;
            d.fy = event.y;
        }

        function dragended(event, d) {
            if (!event.active) simulation.alphaTarget(0);
            d.fx = null;
            d.fy = null;
        }
    </script>
</body>
</html>`;

  // 确保输出目录存在
  const outputDir = path.dirname(outputPath);
  if (outputDir) {
    ensureDir(outputDir);
  }

  writeTextFile(outputPath, htmlContent);
}

/**
 * 创建 visualize 命令
 */
export function createVisualizeCommand(): Command {
  const command = new Command('visualize');

  command
    .description('生成血缘树可视化')
    .option('-t, --tree <path>', '血缘树 JSON 文件路径', 'reports/family_tree.json')
    .option('-f, --format <format>', '输出格式 (text, html, json)', 'html')
    .option('-o, --output <path>', '输出文件路径', 'reports/lineage_visualization.html')
    .action(async (options) => {
      console.log('\n========================================');
      console.log('   病历DNA血缘追踪器 - 可视化生成');
      console.log('========================================\n');

      // 解析路径
      const treePath = path.resolve(options.tree);
      const outputPath = path.resolve(options.output);

      console.log(`血缘树文件: ${treePath}`);
      console.log(`输出格式: ${options.format}`);
      console.log(`输出文件: ${outputPath}`);
      console.log('');

      // 验证格式
      const format = validateFormat(options.format);

      // 加载血缘树
      const tree = loadFamilyTree(treePath);
      if (!tree) {
        process.exit(1);
      }

      // 生成可视化
      try {
        if (format === 'text') {
          const textOutput = visualizeAsText(tree);
          writeTextFile(outputPath, textOutput);
          console.log('✓ ASCII 文本可视化已生成');
          console.log(`  输出文件: ${outputPath}`);
        } else if (format === 'html') {
          generateHtmlVisualization(tree, outputPath);
          console.log('✓ HTML 可视化已生成');
          console.log(`  输出文件: ${outputPath}`);
          console.log('');
          console.log('  提示: 使用浏览器打开 HTML 文件查看交互式可视化');
          console.log('  - 支持缩放和拖拽');
          console.log('  - 鼠标悬停查看节点详情');
          console.log('  - 红色连线表示高度相似 (≥95%)');
        } else if (format === 'json') {
          const jsonOutput = visualizeAsJson(tree);
          writeTextFile(outputPath, jsonOutput);
          console.log('✓ JSON 格式输出已生成');
          console.log(`  输出文件: ${outputPath}`);
        }

        console.log('\n========================================\n');

      } catch (error) {
        console.error('\n✗ 可视化生成失败:', error);
        process.exit(1);
      }
    });

  return command;
}

export default createVisualizeCommand;