/**
 * Analyze 命令 - 执行完整的血缘分析流程
 */

import * as path from 'path';
import * as fs from 'fs';
import { Command } from 'commander';
import { runPythonModule, ensureDir, fileExists } from '../utils';

/**
 * 批量分析进度显示
 */
class BatchProgressDisplay {
  private batchSize: number = 100;
  private parallel: boolean = false;

  setOptions(batchSize: number, parallel: boolean): void {
    this.batchSize = batchSize;
    this.parallel = parallel;
  }

  showBatchInfo(): void {
    console.log('\n----------------------------------------');
    console.log(`  批处理大小: ${this.batchSize}`);
    console.log(`  并行计算: ${this.parallel ? '启用' : '禁用'}`);
    console.log('----------------------------------------');
  }
}

/**
 * 进度显示类
 */
class ProgressDisplay {
  private currentStep: number = 0;
  private totalSteps: number = 4;
  private stepNames: string[] = [
    '向量化病历文本',
    '计算相似度矩阵',
    '构建血缘家族树',
    '生成血缘报告'
  ];

  start(): void {
    console.log('\n========================================');
    console.log('   病历DNA血缘追踪器 - 分析流程');
    console.log('========================================\n');
  }

  showStep(stepName: string, details?: string): void {
    this.currentStep++;
    const progress = `【${this.currentStep}/${this.totalSteps}】`;
    console.log(`\n${progress} ${stepName}...`);
    if (details) {
      console.log(`    ${details}`);
    }
  }

  success(message: string): void {
    console.log(`    ✓ ${message}`);
  }

  error(message: string): void {
    console.log(`    ✗ ${message}`);
  }

  info(message: string): void {
    console.log(`    ℹ ${message}`);
  }

  complete(): void {
    console.log('\n========================================');
    console.log('   分析完成!');
    console.log('========================================\n');
  }
}

/**
 * 解析输入路径（支持文件、目录、glob）
 */
function resolveInputPath(inputPath: string): string {
  // 如果是相对路径，转换为绝对路径
  if (!path.isAbsolute(inputPath)) {
    inputPath = path.resolve(process.cwd(), inputPath);
  }
  return inputPath;
}

/**
 * 验证输入文件
 */
function validateInput(inputPath: string): boolean {
  if (!fileExists(inputPath)) {
    console.error(`\n错误: 输入文件不存在: ${inputPath}`);
    return false;
  }

  const ext = path.extname(inputPath).toLowerCase();
  if (ext !== '.json' && ext !== '.txt') {
    console.error(`\n错误: 不支持的文件格式: ${ext}`);
    console.error('支持的格式: .json, .txt');
    return false;
  }

  return true;
}

/**
 * 执行批量分析流程
 */
async function runBatchAnalysis(
  inputPath: string,
  outputDir: string,
  method: string,
  threshold: number,
  batchSize: number,
  parallel: boolean,
  progress: ProgressDisplay
): Promise<boolean> {
  progress.showStep('批量分析：向量化 + 相似度计算');

  const args = [
    '--input', inputPath,
    '--output', outputDir,
    '--method', method,
    '--similarity-method', 'cosine',
    '--threshold', String(threshold),
    '--batch-size', String(batchSize)
  ];

  if (parallel) {
    args.push('--parallel');
  }

  const result = runPythonModule('src.python.batch_processor', args);

  if (!result.success) {
    progress.error(`批量分析失败: ${result.error}`);
    return false;
  }

  progress.success('批量分析完成');

  // 步骤3: 家族树构建
  const similarityPath = path.join(outputDir, 'similarity_matrix.pkl');
  const familyTreePath = path.join(outputDir, 'family_tree.json');
  const treeSuccess = await runFamilyTree(similarityPath, familyTreePath, threshold, progress);
  if (!treeSuccess) {
    return false;
  }

  // 步骤4: 报告生成
  const reportSuccess = await runReportGenerator(familyTreePath, outputDir, progress);
  if (!reportSuccess) {
    return false;
  }

  return true;
}

/**
 * 执行向量化步骤
 */
async function runVectorizer(
  inputPath: string,
  outputPath: string,
  method: string,
  progress: ProgressDisplay
): Promise<boolean> {
  progress.showStep('步骤1: 向量化病历文本', `输入: ${inputPath}`);

  const args = [
    '--input', inputPath,
    '--output', outputPath,
    '--method', method
  ];

  const result = runPythonModule('src.python.vectorizer', args);

  if (!result.success) {
    progress.error(`向量化失败: ${result.error}`);
    return false;
  }

  progress.success(`向量化完成，输出: ${outputPath}`);
  return true;
}

/**
 * 执行相似度计算步骤
 */
async function runSimilarity(
  vectorsPath: string,
  outputPath: string,
  threshold: number,
  progress: ProgressDisplay
): Promise<boolean> {
  progress.showStep('步骤2: 计算相似度矩阵', `阈值: ${threshold}`);

  const args = [
    '--vectors', vectorsPath,
    '--output', outputPath,
    '--method', 'cosine',
    '--threshold', String(threshold)
  ];

  const result = runPythonModule('src.python.similarity', args);

  if (!result.success) {
    progress.error(`相似度计算失败: ${result.error}`);
    return false;
  }

  progress.success(`相似度矩阵已生成，输出: ${outputPath}`);
  return true;
}

/**
 * 执行家族树构建步骤
 */
async function runFamilyTree(
  similarityPath: string,
  outputPath: string,
  threshold: number,
  progress: ProgressDisplay
): Promise<boolean> {
  progress.showStep('步骤3: 构建血缘家族树', `方法: 贪心算法`);

  const args = [
    '--similarity', similarityPath,
    '--output', outputPath,
    '--method', 'greedy',
    '--threshold', String(threshold)
  ];

  const result = runPythonModule('src.python.family_tree', args);

  if (!result.success) {
    progress.error(`家族树构建失败: ${result.error}`);
    return false;
  }

  progress.success(`血缘家族树已构建，输出: ${outputPath}`);
  return true;
}

/**
 * 执行报告生成步骤
 */
async function runReportGenerator(
  familyTreePath: string,
  outputDir: string,
  progress: ProgressDisplay
): Promise<boolean> {
  progress.showStep('步骤4: 生成血缘报告', `格式: JSON, HTML, Text`);

  const args = [
    '--family-tree', familyTreePath,
    '--output', outputDir,
    '--format', 'all'
  ];

  const result = runPythonModule('src.python.report_generator', args);

  if (!result.success) {
    progress.error(`报告生成失败: ${result.error}`);
    return false;
  }

  progress.success(`血缘报告已生成，输出目录: ${outputDir}`);
  return true;
}

/**
 * 显示分析结果摘要
 */
function displaySummary(
  familyTreePath: string,
  outputDir: string
): void {
  try {
    const treeData = JSON.parse(fs.readFileSync(familyTreePath, 'utf-8'));

    const numNodes = treeData.num_nodes || 0;
    const numFamilies = treeData.num_families || 0;
    const maxDepth = treeData.max_depth || 0;
    const maxGeneration = treeData.max_generation || 0;

    console.log('========================================');
    console.log('          血缘分析结果摘要');
    console.log('========================================');
    console.log(`  病历总数:     ${numNodes}`);
    console.log(`  家族数量:     ${numFamilies}`);
    console.log(`  最大深度:     ${maxDepth}`);
    console.log(`  最大代数:     ${maxGeneration}`);
    console.log('----------------------------------------');

    // 统计家族规模分布
    const familySizes: Record<string, number> = {};
    for (const nodeId in treeData.nodes) {
      const node = treeData.nodes[nodeId];
      if (node.parent === null) {
        // 这是一个根节点
        let size = 1;
        for (const otherId in treeData.nodes) {
          const other = treeData.nodes[otherId];
          if (other.parent === nodeId) {
            size++;
          }
        }
        familySizes[nodeId] = size;
      }
    }

    if (Object.keys(familySizes).length > 0) {
      console.log('  家族规模分布:');
      const sorted = Object.entries(familySizes).sort((a, b) => b[1] - a[1]);
      for (const [familyId, size] of sorted.slice(0, 5)) {
        console.log(`    - ${familyId}: ${size} 个病历`);
      }
    }

    // 查找可疑复制链
    const suspiciousChains: Array<{chain: string[], length: number, avg_similarity: number}> = [];
    for (const nodeId in treeData.nodes) {
      const node = treeData.nodes[nodeId];
      if (node.parent && node.similarity_score >= 0.95) {
        // 追踪完整链
        const chain: string[] = [];
        let current: typeof node | null = node;
        while (current) {
          chain.unshift(current.id);
          const parentId = current.parent;
          current = parentId ? treeData.nodes[parentId] : null;
        }
        if (chain.length >= 3) {
          let totalSim = 0;
          for (let i = 1; i < chain.length; i++) {
            const child = treeData.nodes[chain[i]];
            totalSim += child.similarity_score || 0;
          }
          suspiciousChains.push({
            chain,
            length: chain.length,
            avg_similarity: totalSim / (chain.length - 1)
          });
        }
      }
    }

    if (suspiciousChains.length > 0) {
      console.log('----------------------------------------');
      console.log('  ⚠️  可疑复制链 (高度相似，3代以上):');
      const sortedChains = suspiciousChains.sort((a, b) => b.avg_similarity - a.avg_similarity);
      for (const info of sortedChains.slice(0, 3)) {
        console.log(`    链长度: ${info.length}, 平均相似度: ${(info.avg_similarity * 100).toFixed(1)}%`);
        console.log(`    路径: ${info.chain.join(' → ')}`);
      }
    }

    console.log('========================================\n');

    // 输出报告位置
    console.log('报告文件:');
    const reportsDir = outputDir;
    const jsonReport = path.join(reportsDir, 'lineage_report.json');
    const htmlReport = path.join(reportsDir, 'lineage_report.html');
    const textReport = path.join(reportsDir, 'lineage_report.txt');

    if (fileExists(jsonReport)) {
      console.log(`  - JSON报告: ${jsonReport}`);
    }
    if (fileExists(htmlReport)) {
      console.log(`  - HTML报告: ${htmlReport}`);
    }
    if (fileExists(textReport)) {
      console.log(`  - 文本报告: ${textReport}`);
    }
    console.log('');

  } catch (error) {
    console.error('读取血缘树数据失败:', error);
  }
}

/**
 * 创建 analyze 命令
 */
export function createAnalyzeCommand(): Command {
  const command = new Command('analyze');

  command
    .description('执行完整的血缘分析流程')
    .option('-i, --input <path>', '输入文件或目录路径', 'data/sample_records.json')
    .option('-m, --method <method>', '向量化方法 (tfidf, sentence-bert)', 'tfidf')
    .option('-t, --threshold <value>', '相似度阈值', '0.8')
    .option('-o, --output <path>', '输出目录', 'reports')
    .option('--batch-size <size>', '批处理大小', '100')
    .option('--parallel', '启用并行计算', false)
    .action(async (options) => {
      const progress = new ProgressDisplay();
      progress.start();

      // 解析和验证输入路径
      const inputPath = resolveInputPath(options.input);

      if (!validateInput(inputPath)) {
        process.exit(1);
      }

      // 确保输出目录存在
      const outputDir = path.resolve(options.output);
      ensureDir(outputDir);

      // 创建临时目录
      const tempDir = path.join(outputDir, '.temp');
      ensureDir(tempDir);

      // 解析阈值
      const threshold = parseFloat(options.threshold);
      if (isNaN(threshold) || threshold < 0 || threshold > 1) {
        console.error(`\n错误: 无效的阈值值: ${options.threshold}`);
        console.error('阈值应该在 0 到 1 之间');
        process.exit(1);
      }

      // 验证向量化方法
      const method = options.method.toLowerCase();
      if (method !== 'tfidf' && method !== 'sentence-bert') {
        console.error(`\n错误: 不支持的向量化方法: ${method}`);
        console.error('支持的方法: tfidf, sentence-bert');
        process.exit(1);
      }

      // 解析批处理参数
      const batchSize = parseInt(options.batchSize, 10) || 100;
      const parallel = options.parallel === true || options.parallel === 'true';
      const batchProgress = new BatchProgressDisplay();
      batchProgress.setOptions(batchSize, parallel);

      try {
        // 检查是否使用批量处理模式
        const useBatchMode = batchSize > 100 || parallel;
        const familyTreePath = path.join(outputDir, 'family_tree.json');

        if (useBatchMode) {
          // 使用批量分析模式
          progress.showStep('使用批量分析模式', `批次大小: ${batchSize}, 并行: ${parallel ? '是' : '否'}`);
          batchProgress.showBatchInfo();

          const batchSuccess = await runBatchAnalysis(
            inputPath, outputDir, method, threshold, batchSize, parallel, progress
          );
          if (!batchSuccess) {
            process.exit(1);
          }
        } else {
          // 步骤1: 向量化
          const vectorsPath = path.join(tempDir, 'vectors.pkl');
          const vectorizerSuccess = await runVectorizer(inputPath, vectorsPath, method, progress);
          if (!vectorizerSuccess) {
            process.exit(1);
          }

          // 步骤2: 相似度计算
          const similarityPath = path.join(tempDir, 'similarity.pkl');
          const similaritySuccess = await runSimilarity(vectorsPath, similarityPath, threshold, progress);
          if (!similaritySuccess) {
            process.exit(1);
          }

          // 步骤3: 家族树构建
          const treeSuccess = await runFamilyTree(similarityPath, familyTreePath, threshold, progress);
          if (!treeSuccess) {
            process.exit(1);
          }

          // 步骤4: 报告生成
          const reportSuccess = await runReportGenerator(familyTreePath, outputDir, progress);
          if (!reportSuccess) {
            process.exit(1);
          }
        }

        progress.complete();

        // 显示结果摘要
        displaySummary(familyTreePath, outputDir);

        // 清理临时文件
        try {
          fs.rmSync(tempDir, { recursive: true, force: true });
        } catch {
          // 忽略清理错误
        }

      } catch (error) {
        console.error('\n分析过程中发生错误:', error);
        process.exit(1);
      }
    });

  return command;
}

export default createAnalyzeCommand;