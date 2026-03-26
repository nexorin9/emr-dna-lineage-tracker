# 病历DNA血缘追踪器 - 完整示例

本文档提供常见使用场景的完整示例。

## 示例目录

- [示例 1：快速分析](#示例-1快速分析)
- [示例 2：复制检测](#示例-2复制检测)
- [示例 3：完整血缘分析](#示例-3完整血缘分析)
- [示例 4：血缘溯源](#示例-4血缘溯源)
- [示例 5：批量数据处理](#示例-5批量数据处理)
- [示例 6：自定义配置](#示例-6自定义配置)
- [示例 7：异常检测](#示例-7异常检测)

---

## 示例 1：快速分析

最简单的工作流程，使用默认配置分析病历数据。

### 场景

有一批新产生的病历数据 `data/sample_records.json`，需要快速检查是否存在异常的相似度模式。

### 步骤

```bash
# 1. 进入项目目录
cd emr-dna-lineage-tracker

# 2. 确认数据文件存在
ls -la data/sample_records.json

# 3. 执行分析
node dist/index.js analyze --input data/sample_records.json --output reports/quick_analysis
```

### 输出

```
========================================
   病历DNA血缘追踪器 - 分析流程
========================================

【1/4】 步骤1: 向量化病历文本...
    输入: data/sample_records.json
    ✓ 向量化完成，输出: reports/quick_analysis/.temp/vectors.pkl

【2/4】 步骤2: 计算相似度矩阵...
    阈值: 0.8
    ✓ 相似度矩阵已生成，输出: reports/quick_analysis/.temp/similarity.pkl

【3/4】 步骤3: 构建血缘家族树...
    方法: 贪心算法
    ✓ 血缘家族树已构建，输出: reports/quick_analysis/family_tree.json

【4/4】 步骤4: 生成血缘报告...
    格式: JSON, HTML, Text
    ✓ 血缘报告已生成，输出目录: reports/quick_analysis

========================================
   分析完成!
========================================

========================================
          血缘分析结果摘要
========================================
  病历总数:     10
  家族数量:     10
  最大深度:     0
  最大代数:     9
----------------------------------------
  家族规模分布:
    - sample_001: 1 个病历
    - sample_002: 1 个病历
    - sample_003: 1 个病历
    ...

报告文件:
  - JSON报告: reports/quick_analysis/lineage_report.json
  - HTML报告: reports/quick_analysis/lineage_report.html
```

### 生成的文件

```
reports/quick_analysis/
├── family_tree.json          # 血缘树结构数据
├── lineage_report.json       # JSON 格式完整报告
├── lineage_report.html       # HTML 格式可视化报告
├── lineage_report.txt        # 文本格式报告
└── .temp/                    # 临时文件（向量化、相似度矩阵）
    ├── vectors.pkl
    └── similarity.pkl
```

---

## 示例 2：复制检测

检测疑似批量复制粘贴的病历。

### 场景

收到一批可疑的病历数据 `data/copied_records.json`，需要确认是否存在复制行为，并追溯复制来源。

### 步骤

```bash
# 1. 执行分析
node dist/index.js analyze \
    --input data/copied_records.json \
    --output reports/copy_detection \
    --threshold 0.8

# 2. 生成可视化（文本格式，便于快速查看）
node dist/index.js visualize \
    --tree reports/copy_detection/family_tree.json \
    --format text \
    --output reports/copy_detection/lineage_tree.txt

# 3. 导出 Markdown 报告
node dist/index.js export \
    --tree reports/copied/family_tree.json \
    --format markdown \
    --output reports/copy_detection/report.md
```

### 可视化输出

```
═══════════════════════════════════════════════════════════════════════
                        病历DNA血缘树 - 文本可视化
═══════════════════════════════════════════════════════════════════════

病历总数: 5
家族数量: 4
最大深度: 1
最大代数: 4
多父节点数: 0
合并点数: 0

───────────────────────────────────────────────────────────────────────

【家族 1】 祖先: copied_001 (2 个病历)
───────────────────────────────────────────────────────────────────────
└── copied_002 [第1代] (深度1) [相似度: 100.0%]

【家族 2】 祖先: copied_003 (1 个病历)
───────────────────────────────────────────────────────────────────────

【家族 3】 祖先: copied_004 (1 个病历)
───────────────────────────────────────────────────────────────────────

【家族 4】 祖先: copied_005 (1 个病历)
───────────────────────────────────────────────────────────────────────

───────────────────────────────────────────────────────────────────────
图例:
  ├──/└──  亲子关系
  [第X代]      血缘代数
  (深度X)      节点深度
  [相似度:X%]  与父节点相似度

═══════════════════════════════════════════════════════════════════════
```

### Markdown 报告摘要

```markdown
# 病历DNA血缘分析报告

**生成时间**: 2026/3/26 13:02:36

## 统计摘要

| 指标 | 值 |
|------|-----|
| 病历总数 | 5 |
| 家族数量 | 4 |
| 最大深度 | 1 |
| 最大代数 | 4 |

## 家族详情

### 家族 1: copied_001
- **祖先节点**: copied_001
- **家族规模**: 2 个病历
- **代数**: 第 0 代

#### 子孙节点
| 节点ID | 父节点 | 相似度 | 代数 | 深度 |
|--------|--------|--------|------|------|
| copied_002 | copied_001 | 100.0% | 第 1 代 | 1 |

## 血缘关系完整列表

| 子节点 | 父节点 | 相似度 | 代数 |
|--------|--------|--------|------|
| copied_002 | copied_001 | 100.0% | 第 1 代 |
```

---

## 示例 3：完整血缘分析

对合并后的完整数据集进行血缘分析。

### 场景

将多个数据源合并分析，构建完整的血缘关系图谱。

### 步骤

```bash
# 1. 合并数据文件
cat data/sample_records.json data/copied_records.json data/mixed_records.json > data/all_records.json

# 2. 执行完整分析
node dist/index.js analyze \
    --input data/all_records.json \
    --output reports/full_analysis \
    --method tfidf \
    --threshold 0.8

# 3. 生成 HTML 可视化
node dist/index.js visualize \
    --tree reports/full_analysis/family_tree.json \
    --format html \
    --output reports/full_analysis/lineage_visualization.html

# 4. 导出完整报告
node dist/index.js export \
    --tree reports/full_analysis/family_tree.json \
    --format markdown \
    --output reports/full_analysis/full_report.md

# 5. 导出 CSV 格式（便于后续数据分析）
node dist/index.js export \
    --tree reports/full_analysis/family_tree.json \
    --format csv \
    --output reports/full_analysis/lineage_pairs.csv
```

### 预期结果

```
血缘分析结果摘要:
  病历总数:     20        # 10 + 5 + 5
  家族数量:     10        # 正常独立病历 + 复制病历
  最大深度:     1         # 复制层级
  最大代数:     9         # 溯源代数
```

---

## 示例 4：血缘溯源

追踪特定病历的完整血缘链。

### 场景

发现一份可疑病历 `copied_001`，需要追溯其祖先和后代。

### 步骤

```bash
# 1. 首先确保已有血缘树数据
# 如果没有，先执行分析
node dist/index.js analyze --input data/copied_records.json --output reports/copy_detection

# 2. 追踪血缘关系
node dist/index.js trace \
    --tree reports/copy_detection/family_tree.json \
    --id copied_001 \
    --direction both \
    --output reports/copy_detection/trace_copied_001.json
```

### 溯源报告示例

```json
{
  "record_id": "copied_001",
  "ancestors": [],
  "descendants": [
    {
      "id": "copied_002",
      "similarity_score": 1.0,
      "generation": 1,
      "depth": 1
    }
  ],
  "lineage_depth": 1,
  "lineage_quality_score": 1.0,
  "copy_ratio": 0.95,
  "trace_timestamp": "2026-03-26T13:02:36.000Z"
}
```

### 查看所有血缘链

```bash
# 追踪所有病历的血缘链
for id in $(cat data/copied_records.json | jq -r '.[].id'); do
    node dist/index.js trace \
        --tree reports/copy_detection/family_tree.json \
        --id "$id" \
        --direction both \
        --output "reports/copy_detection/trace_${id}.json"
done
```

---

## 示例 5：批量数据处理

处理大规模病历数据。

### 场景

有数千份病历需要分析，需要启用批量处理和并行计算。

### 步骤

```bash
# 1. 使用批量处理模式
node dist/index.js analyze \
    --input data/large_dataset.json \
    --output reports/batch_analysis \
    --batch-size 500 \
    --parallel \
    --method tfidf

# 2. 检查内存使用（详细日志模式）
node dist/index.js --verbose analyze \
    --input data/large_dataset.json \
    --output reports/batch_analysis \
    --batch-size 500 \
    --parallel
```

### 性能优化建议

| 数据规模 | 建议配置 |
|----------|----------|
| < 100 份 | 默认配置，无需优化 |
| 100-1000 份 | `--batch-size 100` |
| 1000-10000 份 | `--batch-size 500 --parallel` |
| > 10000 份 | `--batch-size 1000 --parallel`，确保 16GB+ 内存 |

---

## 示例 6：自定义配置

使用自定义配置文件调整分析参数。

### 场景

需要使用更高的相似度阈值来减少误报。

### 步骤

```bash
# 1. 创建自定义配置文件
cat > custom_config.yaml << 'EOF'
# 自定义配置 - 高敏感度模式
threshold: 0.85
vectorizer: tfidf
similarity: cosine
tree_builder: greedy
report_format: all
output_dir: reports_high_threshold
log_level: info
min_similarity_for_copy: 0.95
EOF

# 2. 使用自定义配置执行分析
node dist/index.js \
    --config custom_config.yaml \
    analyze \
    --input data/sample_records.json
```

### 配置对比

| 配置项 | 默认值 | 高敏感度 |
|--------|--------|----------|
| threshold | 0.8 | 0.85 |
| min_similarity_for_copy | 0.95 | 0.95 |

---

## 示例 7：异常检测

使用内置的异常检测功能发现可疑模式。

### 场景

需要检测超大家族、异常深度、时间倒置等异常模式。

### 步骤

```bash
# 1. 执行标准分析
node dist/index.js analyze \
    --input data/copied_records.json \
    --output reports/anomaly_detection

# 2. 使用 Python 模块进行异常检测
python -m src.python.anomaly_detector \
    --tree reports/anomaly_detection/family_tree.json \
    --output reports/anomaly_detection/anomalies.json
```

### 异常检测报告示例

```json
{
  "anomalies": [
    {
      "type": "large_family",
      "severity": "warning",
      "family_id": "family_001",
      "description": "家族节点数超过阈值",
      "details": {
        "node_count": 15,
        "threshold": 10,
        "excess_ratio": 0.5
      }
    },
    {
      "type": "deep_lineage",
      "severity": "info",
      "family_id": "family_002",
      "description": "血缘深度超过合理范围",
      "details": {
        "depth": 8,
        "threshold": 5
      }
    }
  ],
  "summary": {
    "total_anomalies": 2,
    "by_severity": {
      "critical": 0,
      "warning": 1,
      "info": 1
    }
  }
}
```

### 常见异常类型

| 异常类型 | 说明 | 严重程度 |
|----------|------|----------|
| `large_family` | 家族节点数过多 | warning |
| `deep_lineage` | 血缘深度异常 | info |
| `time_inversion` | 时间倒置（子早于父） | warning |
| `cycle_reference` | 循环引用 | critical |
| `rapid_copy` | 快速连续复制 | warning |
| `anomalous_similarity` | 异常相似度 | info |

---

## 示例 8：性能基准测试

运行基准测试评估系统性能。

### 场景

需要评估不同配置下的性能表现。

### 步骤

```bash
# 1. 运行性能基准测试
python -m src.python.benchmark \
    --size 50 \
    --no-save

# 2. 比较不同向量化方法
python -m src.python.benchmark \
    --size 30 \
    --compare-vectorizers \
    --no-save
```

### 基准测试输出示例

```
========================================
      病历DNA血缘追踪器 - 性能基准测试
========================================

测试配置:
  - 测试数据规模: 50 份病历
  - 向量化方法: TF-IDF
  - 相似度计算: Cosine
  - 树构建算法: Greedy

性能报告:
========================================

1. 向量化性能:
   - 方法: TF-IDF
   - 总耗时: 0.123s
   - 平均耗时/病历: 0.0025s

2. 相似度计算性能:
   - 方法: Cosine
   - 总耗时: 0.045s
   - 平均耗时/病历: 0.0009s

3. 树构建性能:
   - 方法: Greedy
   - 总耗时: 0.012s

4. 内存使用:
   - 峰值内存: 45.2 MB
   - 平均内存: 38.7 MB

========================================
   基准测试完成
========================================
```

---

## 示例 9：集成到现有系统

将血缘追踪器集成到现有的病案管理系统中。

### 场景

作为病案室的质量控制工具，定期检查新病历。

### 集成方案

```bash
#!/bin/bash
# emr_quality_check.sh - 病历质量检查脚本

# 配置
INPUT_DIR="/path/to/emr/data"
OUTPUT_DIR="/path/to/reports"
THRESHOLD=0.8

# 获取最近修改的病历文件
RECENT_FILES=$(find "$INPUT_DIR" -name "*.json" -mtime -1)

# 执行分析
for file in $RECENT_FILES; do
    echo "检查病历文件: $file"
    node dist/index.js analyze \
        --input "$file" \
        --output "$OUTPUT_DIR/$(basename $file)" \
        --threshold $THRESHOLD

    # 检查是否有高相似度对
    SIMILAR_PAIRS=$(jq '.similar_pairs | length' "$OUTPUT_DIR/$(basename $file)/lineage_report.json")
    if [ "$SIMILAR_PAIRS" -gt 0 ]; then
        echo "⚠️ 发现 $SIMILAR_PAIRS 对可疑相似病历"
    fi
done

echo "检查完成"
```

---

## 故障排除

### 问题：内存不足

```bash
# 减小批处理大小
node dist/index.js analyze --input data/large.json --batch-size 50

# 使用更高效的向量化方法
node dist/index.js analyze --input data/large.json --method tfidf
```

### 问题：分析时间过长

```bash
# 启用并行计算
node dist/index.js analyze --input data/large.json --parallel

# 简化相似度计算
python -m src.python.similarity --method cosine
```

### 问题：相似度结果不符合预期

```bash
# 调整阈值
node dist/index.js analyze --input data/test.json --threshold 0.75

# 使用不同的相似度计算方法
node dist/index.js analyze --input data/test.json --similarity euclidean
```
