# 病历DNA血缘追踪器 - 命令行使用文档

## 目录

- [安装](#安装)
- [全局选项](#全局选项)
- [命令概述](#命令概述)
- [analyze 命令](#analyze-命令)
- [visualize 命令](#visualize-命令)
- [export 命令](#export-命令)
- [trace 命令](#trace-命令)
- [config 命令](#config-命令)
- [配置文件](#配置文件)

---

## 安装

### 环境要求

- Python 3.10+
- Node.js 16+
- npm 或 yarn

### 安装步骤

```bash
# 克隆或下载项目
cd emr-dna-lineage-tracker

# 安装 Python 依赖
pip install -r requirements.txt

# 安装 Node.js 依赖
npm install

# 编译 TypeScript
npx tsc
```

---

## 全局选项

所有命令都支持以下全局选项：

| 选项 | 说明 |
|------|------|
| `-V, --version` | 输出版本号 |
| `-c, --config <path>` | 指定配置文件路径 |
| `-v, --verbose` | 输出详细日志 |
| `-q, --quiet` | 只输出关键信息 |
| `-l, --log-file <path>` | 指定日志输出文件 |
| `-h, --help` | 显示帮助信息 |

### 示例

```bash
# 显示版本
node dist/index.js --version

# 显示帮助
node dist/index.js --help

# 使用配置文件
node dist/index.js --config custom_config.yaml analyze --input data/test.json

# 详细日志模式
node dist/index.js --verbose analyze --input data/test.json

# 输出日志到文件
node dist/index.js --log-file app.log analyze --input data/test.json
```

---

## 命令概述

| 命令 | 功能 |
|------|------|
| `analyze` | 执行完整的血缘分析流程 |
| `visualize` | 生成血缘树可视化 |
| `export` | 导出分析结果 |
| `trace` | 追踪特定病历的完整血缘链 |
| `config` | 查看或修改配置 |
| `help` | 显示帮助信息 |

---

## analyze 命令

执行完整的血缘分析流程，包括向量化、相似度计算、家族树构建和报告生成。

### 用法

```bash
node dist/index.js analyze [选项]
```

### 选项

| 选项 | 说明 | 默认值 |
|------|------|--------|
| `-i, --input <path>` | 输入文件或目录路径 | `data/sample_records.json` |
| `-m, --method <method>` | 向量化方法 (`tfidf`, `sentence-bert`) | `tfidf` |
| `-t, --threshold <value>` | 相似度阈值 (0-1) | `0.8` |
| `-o, --output <path>` | 输出目录 | `reports` |
| `--batch-size <size>` | 批处理大小 | `100` |
| `--parallel` | 启用并行计算 | `false` |

### 示例

```bash
# 基本用法
node dist/index.js analyze --input data/sample_records.json

# 指定输出目录
node dist/index.js analyze --input data/sample_records.json --output my_reports/

# 使用 sentence-bert 向量化方法
node dist/index.js analyze --input data/sample_records.json --method sentence-bert

# 调整相似度阈值
node dist/index.js analyze --input data/sample_records.json --threshold 0.85

# 启用并行计算
node dist/index.js analyze --input data/sample_records.json --parallel

# 批量处理模式
node dist/index.js analyze --input data/large_dataset.json --batch-size 500 --parallel
```

### 输出

```
========================================
   病历DNA血缘追踪器 - 分析流程
========================================

【1/4】 步骤1: 向量化病历文本...
    输入: data/sample_records.json
    ✓ 向量化完成，输出: reports/.temp/vectors.pkl

【2/4】 步骤2: 计算相似度矩阵...
    阈值: 0.8
    ✓ 相似度矩阵已生成，输出: reports/.temp/similarity.pkl

【3/4】 步骤3: 构建血缘家族树...
    方法: 贪心算法
    ✓ 血缘家族树已构建，输出: reports/family_tree.json

【4/4】 步骤4: 生成血缘报告...
    格式: JSON, HTML, Text
    ✓ 血缘报告已生成，输出目录: reports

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
    ...

报告文件:
  - JSON报告: reports/lineage_report.json
  - HTML报告: reports/lineage_report.html
```

---

## visualize 命令

生成血缘树可视化，支持文本、HTML 和 JSON 三种格式。

### 用法

```bash
node dist/index.js visualize [选项]
```

### 选项

| 选项 | 说明 | 默认值 |
|------|------|--------|
| `-t, --tree <path>` | 血缘树 JSON 文件路径 | `reports/family_tree.json` |
| `-f, --format <format>` | 输出格式 (`text`, `html`, `json`) | `html` |
| `-o, --output <path>` | 输出文件路径 | `reports/lineage_visualization.html` |

### 示例

```bash
# 生成 HTML 可视化（力导向图）
node dist/index.js visualize --tree reports/family_tree.json --format html

# 生成文本可视化
node dist/index.js visualize --tree reports/family_tree.json --format text --output reports/lineage_tree.txt

# 生成 JSON 可视化数据
node dist/index.js visualize --tree reports/family_tree.json --format json --output reports/visualization_data.json
```

### 文本可视化输出示例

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
  [多源:...]   多父节点（多源复制）
  [合并点]     两个家族融合点
  [稀释:X%]    血缘稀释度

═══════════════════════════════════════════════════════════════════════
```

---

## export 命令

导出分析结果，支持 JSON、CSV 和 Markdown 三种格式。

### 用法

```bash
node dist/index.js export [选项]
```

### 选项

| 选项 | 说明 | 默认值 |
|------|------|--------|
| `-t, --tree <path>` | 血缘树 JSON 文件路径 | `reports/family_tree.json` |
| `-f, --format <format>` | 导出格式 (`json`, `csv`, `markdown`) | `json` |
| `-o, --output <path>` | 输出文件路径 | `reports/export.json` |

### 示例

```bash
# 导出为 JSON
node dist/index.js export --tree reports/family_tree.json --format json --output reports/export.json

# 导出为 CSV
node dist/index.js export --tree reports/family_tree.json --format csv --output reports/export.csv

# 导出为 Markdown
node dist/index.js export --tree reports/family_tree.json --format markdown --output reports/report.md
```

### CSV 导出格式

```csv
child_id,parent_id,similarity_score,generation,depth,text_preview
copied_002,copied_001,1.0,1,1,"copied_002..."
```

### Markdown 导出格式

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
```

---

## trace 命令

追踪特定病历的完整血缘链，支持向前追踪祖先和向后追踪后代。

### 用法

```bash
node dist/index.js trace [选项]
```

### 选项

| 选项 | 说明 | 默认值 |
|------|------|--------|
| `-t, --tree <path>` | 血缘树 JSON 文件路径 | `reports/family_tree.json` |
| `-i, --id <id>` | 病历 ID | - |
| `-d, --direction <dir>` | 追踪方向 (`ancestors`, `descendants`, `both`) | `both` |
| `-o, --output <path>` | 输出文件路径 | - |

### 示例

```bash
# 追踪病历的所有血缘关系
node dist/index.js trace --tree reports/family_tree.json --id sample_001

# 只追踪祖先（父节点）
node dist/index.js trace --tree reports/family_tree.json --id sample_001 --direction ancestors

# 只追踪后代（子节点）
node dist/index.js trace --tree reports/family_tree.json --id sample_001 --direction descendants

# 输出到文件
node dist/index.js trace --tree reports/family_tree.json --id sample_001 --output reports/trace_result.json
```

### 溯源报告输出示例

```json
{
  "record_id": "copied_001",
  "ancestors": [
    {
      "id": "sample_001",
      "similarity_score": 1.0,
      "generation": -1,
      "depth": 1
    }
  ],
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
  "copy_ratio": 0.95
}
```

---

## config 命令

查看或修改当前配置。

### 用法

```bash
node dist/index.js config [选项]
```

### 选项

| 选项 | 说明 |
|------|------|
| `--show` | 显示当前配置 |
| `--set <key=value>` | 设置配置项 |

### 示例

```bash
# 显示当前配置
node dist/index.js config --show

# 设置配置项
node dist/index.js config --set threshold=0.85
node dist/index.js config --set vectorizer=sentence-bert
```

### 配置优先级

命令行参数 > 环境变量 > 配置文件 > 默认值

---

## 配置文件

默认配置文件为 `config.yaml`，位于项目根目录。

### 配置项说明

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `threshold` | 相似度阈值 (0-1) | `0.8` |
| `vectorizer` | 向量化方法 | `tfidf` |
| `similarity` | 相似度计算方法 | `cosine` |
| `tree_builder` | 家族树构建方法 | `greedy` |
| `report_format` | 报告格式 | `all` |
| `output_dir` | 输出目录 | `reports` |
| `data_dir` | 数据目录 | `data` |
| `log_level` | 日志级别 | `info` |
| `vectorizer_batch_size` | 向量化批处理大小 | `100` |
| `similarity_batch_size` | 相似度计算批处理大小 | `1000` |
| `min_similarity_for_copy` | 最小复制相似度阈值 | `0.95` |
| `max_lineage_depth` | 最大血缘深度 | `10` |
| `parallel` | 启用并行计算 | `false` |
| `python_path` | Python 可执行文件路径 | `python` |
| `language` | 默认语言 | `zh` |

### config.yaml 示例

```yaml
# 病历DNA血缘追踪器 - 默认配置

# 相似度阈值 (0-1)
threshold: 0.8

# 向量化方法 (tfidf, sentence-bert)
vectorizer: tfidf

# 相似度计算方法 (cosine, euclidean, jaccard)
similarity: cosine

# 家族树构建方法 (greedy, hierarchical, mst)
tree_builder: greedy

# 报告格式 (json, html, text, all)
report_format: all

# 输出目录
output_dir: reports

# 数据目录
data_dir: data

# 日志级别 (error, warn, info, debug)
log_level: info

# 向量化批处理大小
vectorizer_batch_size: 100

# 相似度计算批处理大小
similarity_batch_size: 1000

# 最小相似度阈值（用于异常检测）
min_similarity_for_copy: 0.95

# 最大血缘深度
max_lineage_depth: 10

# 启用并行计算
parallel: false

# Python 可执行文件路径
python_path: python

# 默认语言 (zh, en)
language: zh
```

---

## 数据输入格式

### JSON 文件格式

```json
[
  {
    "id": "病历唯一标识符",
    "department": "科室（可选）",
    "text": "病历文本内容",
    "note": "备注（可选）"
  }
]
```

### 示例

```json
[
  {
    "id": "sample_001",
    "department": "呼吸内科",
    "text": "患者男性，65岁，因反复咳嗽、咳痰10年，加重伴气促1周入院。..."
  },
  {
    "id": "sample_002",
    "department": "消化内科",
    "text": "患者女性，45岁，因上腹部疼痛伴反酸2月余就诊。..."
  }
]
```

---

## 向量化方法说明

### TF-IDF

基于词频和文档频率的向量化方法，适用于大多数场景。

```bash
node dist/index.js analyze --input data/sample_records.json --method tfidf
```

**特点**：
- 计算速度快
- 内存占用小
- 对短文本效果良好

### Sentence-BERT

基于预训练 sentence-transformers 模型的句子嵌入方法，效果更好但需要更多计算资源。

```bash
node dist/index.js analyze --input data/sample_records.json --method sentence-bert
```

**特点**：
- 语义理解更强
- 处理同义词能力更好
- 需要安装 sentence-transformers 依赖

---

## 相似度计算方法说明

### 余弦相似度 (cosine)

计算向量夹角的余弦值，范围 [0, 1]。

```yaml
similarity: cosine
```

### 欧氏距离 (euclidean)

计算向量之间的欧氏距离，值越小越相似。

```yaml
similarity: euclidean
```

### Jaccard 相似度 (jaccard)

基于词集合的交集与并集比值，范围 [0, 1]。

```yaml
similarity: jaccard
```

---

## 家族树构建方法说明

### 贪心算法 (greedy)

每次选择最相似的未分配病历作为子节点，速度快但可能陷入局部最优。

```yaml
tree_builder: greedy
```

### 层次聚类 (hierarchical)

自底向上合并相似的病历，形成层次结构。

```yaml
tree_builder: hierarchical
```

### 最小生成树 (mst)

基于 NetworkX 的最大生成树算法，保证整体相似度最大化。

```yaml
tree_builder: mst
```
