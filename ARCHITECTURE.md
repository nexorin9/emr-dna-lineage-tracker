# 病历DNA血缘追踪器 - 系统架构

本文档描述病历DNA血缘追踪器的技术架构和设计决策。

## 目录

- [架构概述](#架构概述)
- [技术栈](#技术栈)
- [模块设计](#模块设计)
- [数据流](#数据流)
- [核心算法](#核心算法)
- [CLI 架构](#cli-架构)
- [目录结构](#目录结构)

---

## 架构概述

```
┌─────────────────────────────────────────────────────────────────┐
│                        CLI 交互层 (TypeScript)                   │
│  ┌─────────┐ ┌──────────┐ ┌────────┐ ┌────────┐ ┌────────┐     │
│  │ analyze │ │ visualize│ │ export │ │ trace  │ │ config │     │
│  └────┬────┘ └────┬─────┘ └───┬────┘ └───┬────┘ └────────┘     │
│       │           │           │          │                      │
│       └───────────┴───────────┴──────────┘                      │
│                         │                                        │
│                    Python 子进程调用                              │
└─────────────────────────┬───────────────────────────────────────┘
                          │
┌─────────────────────────┴───────────────────────────────────────┐
│                      核心处理层 (Python)                          │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐             │
│  │  Vectorizer  │ │  Similarity   │ │  FamilyTree  │             │
│  │   向量化模块  │ │   相似度计算   │ │   家族树构建  │             │
│  └──────┬───────┘ └──────┬───────┘ └──────┬───────┘             │
│         │                │                │                      │
│         └────────────────┴────────────────┘                      │
│                          │                                        │
│         ┌────────────────┴────────────────┐                     │
│         │        Report Generator         │                     │
│         │         报告生成模块             │                     │
│         └────────────────┬────────────────┘                     │
│                          │                                        │
│    ┌─────────────────────┼─────────────────────┐                │
│    │                     │                     │                │
│    ▼                     ▼                     ▼                │
│ ┌────────┐        ┌────────────┐        ┌────────────┐          │
│ │ Lineage│        │  Anomaly   │        │  Benchmark │          │
│ │ Tracer │        │  Detector  │        │  性能基准   │          │
│ │ 溯源追踪│        │ 异常检测   │        │            │          │
│ └────────┘        └────────────┘        └────────────┘          │
└─────────────────────────────────────────────────────────────────┘
```

---

## 技术栈

### Python 核心模块

| 库/模块 | 用途 |
|---------|------|
| scikit-learn | TF-IDF 向量化实现 |
| sentence-transformers | Sentence-BERT 句子嵌入 |
| networkx | 图结构与最小生成树 |
| numpy | 数值计算与向量化操作 |
| scipy | 稀疏矩阵支持 |
| jinja2 | HTML 报告模板渲染 |

### TypeScript CLI 层

| 库/模块 | 用途 |
|---------|------|
| commander | 命令行框架 |
| d3.js | 数据可视化 |
| js-yaml | YAML 配置文件解析 |
| typescript | 类型安全 |

---

## 模块设计

### 1. Vectorizer（向量化模块）

**文件**: `src/python/vectorizer.py`

**职责**: 将病历文本转换为数值向量

**类**:

```
VectorizerFactory
├── TfidfVectorizerImpl
│   ├── fit_transform(texts)
│   ├── transform(texts)
│   └── transform_sparse(sparse_matrix)
└── SentenceEmbeddingVectorizer
    ├── fit_transform(texts)
    └── transform(texts)
```

**设计决策**:

- 使用字符级 n-grams（`analyzer='char'`），更适合中文病历文本
- 支持 TF-IDF 和 Sentence-BERT 两种向量化方法
- 通过工厂模式支持运行时切换

### 2. Similarity（相似度计算模块）

**文件**: `src/python/similarity.py`

**职责**: 计算病历向量之间的相似度

**类**:

```
SimilarityFactory
├── CosineSimilarity
│   ├── compute(v1, v2)
│   └── compute_matrix(vectors)
├── EuclideanDistance
│   ├── compute(v1, v2)
│   └── compute_matrix(vectors)
└── JaccardSimilarity
    ├── compute(set1, set2)
    └── compute_matrix(vectors)
```

**设计决策**:

- 欧氏距离使用向量化公式避免嵌套循环：`dist(i,j) = sqrt(||vi||^2 + ||vj||^2 - 2*vi·vj)`

### 3. FamilyTree（家族树构建模块）

**文件**: `src/python/family_tree.py`

**职责**: 基于相似度矩阵构建血缘家族树

**类**:

```
FamilyNode
├── id: str
├── text: str
├── children: List[FamilyNode]
├── parent: Optional[str]
├── parents: List[str]  # 多父节点支持
├── similarity_score: float
├── depth: int
├── generation: int
├── dilution_score: float  # 血缘稀释度
├── is_merge_point: bool   # 合并点标识
└── metadata: dict

TreeBuilderFactory
├── HierarchicalClustering
│   └── build(similarity_matrix, record_ids)
├── GreedyTreeBuilder
│   └── build(similarity_matrix, record_ids)
└── MinimumSpanningTree
    └── build(similarity_matrix, record_ids)
```

**设计决策**:

- 支持多父节点，允许检测多源复制
- 血缘稀释度追踪多代复制的相似度衰减
- 合并点检测识别两个家族的融合

### 4. ReportGenerator（报告生成模块）

**文件**: `src/python/report_generator.py`

**职责**: 生成血缘分析报告

**类**:

```
ReportGenerator
├── generate_json_report()
├── generate_html_report()
└── generate_text_report()

LineageSummary
├── get_family_details()
├── get_copy_statistics()
└── get_suspicious_chains()
```

**设计决策**:

- Jinja2 模板分离，报告样式可自定义
- LLM 叙述生成为可选功能，不影响核心流程

### 5. LineageTracer（血缘溯源模块）

**文件**: `src/python/lineage_tracer.py`

**职责**: 追踪特定病历的血缘链

**类**:

```
LineageTracer
├── trace_ancestors(record_id)
├── trace_descendants(record_id)
├── trace_full_lineage(record_id)
├── calculate_lineage_depth(record_id)
├── calculate_lineage_quality_score(record_id)
└── generate_trace_report(record_id)
```

### 6. AnomalyDetector（异常检测模块）

**文件**: `src/python/anomaly_detector.py`

**职责**: 检测血缘树中的异常模式

**异常类型**:

| 异常类型 | 说明 |
|----------|------|
| `large_family` | 家族节点数超过阈值 |
| `deep_lineage` | 血缘深度超过阈值 |
| `time_inversion` | 子病历时间早于父病历 |
| `cycle_reference` | 循环引用 |
| `rapid_copy` | 快速连续复制 |
| `anomalous_similarity` | 异常相似度 |

### 7. BatchProcessor（批量处理模块）

**文件**: `src/python/batch_processor.py`

**职责**: 处理大规模病历数据

**类**:

```
BatchAnalysisPipeline
├── BatchVectorizer
├── ParallelSimilarityCalculator
└── BatchProgressManager
```

**设计决策**:

- 分批加载避免内存溢出
- 多进程并行计算相似度
- 检查点机制支持中断恢复

---

## 数据流

### 完整分析流程

```
病历数据 (JSON)
    │
    ▼
┌─────────────────┐
│   Vectorizer    │  TF-IDF / Sentence-BERT
│   向量化模块      │  → 病历向量
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Similarity    │  Cosine / Euclidean / Jaccard
│   相似度计算     │  → 相似度矩阵
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   FamilyTree    │  Greedy / Hierarchical / MST
│   家族树构建     │  → 血缘家族树
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   ReportGen    │  JSON / HTML / Text
│   报告生成      │  → 分析报告
└─────────────────┘
```

### 中间数据持久化

```
.data/
├── vectors.pkl         # 向量化结果
├── similarity.pkl      # 相似度矩阵
└── family_tree.json    # 血缘树结构
```

---

## 核心算法

### 1. TF-IDF 向量化

```python
# 字符级 n-grams TF-IDF
vectorizer = TfidfVectorizer(
    analyzer='char',
    ngram_range=(2, 4),  # 2-4 字符组合
    max_features=5000,
    sublinear_tf=True     # 使用对数词频
)
```

**为什么用字符级 n-grams？**

- 中文病历不需要分词
- 能捕捉书写习惯（标点、格式）
- 对同义词不敏感，更关注风格

### 2. 贪心家族树构建

```python
def build_greedy_tree(similarity_matrix, record_ids):
    # 1. 选择最高相似度的病历对
    # 2. 将低相似度的作为根节点
    # 3. 迭代分配其余病历
    #    - 找到未分配病历的最高相似度已分配病历
    #    - 如果相似度 > 阈值，建立父子关系
```

### 3. 血缘稀释度计算

```python
def calculate_dilution(generation):
    # 稀释度 = 0.95^generation
    # 每增加一代，相似度衰减 5%
    return 0.95 ** generation
```

---

## CLI 架构

### TypeScript 主入口

**文件**: `src/ts/index.ts`

```
Commander 配置
├── 全局选项 (-V, -c, -v, -q, -l, -h)
└── 命令
    ├── analyze
    ├── visualize
    ├── export
    ├── trace
    └── config
```

### Python 子进程调用

```typescript
// 执行 Python 模块
async function runPythonModule(module: string, args: string[]) {
    const pythonPath = config.python_path || 'python';
    const modulePath = `src.python.${module}`;

    return spawn(pythonPath, ['-m', modulePath, ...args], {
        cwd: process.cwd()
    });
}
```

### 配置优先级

```
命令行参数 > 环境变量 > config.yaml > 默认值
```

---

## 目录结构

```
emr-dna-lineage-tracker/
├── src/
│   ├── python/                    # Python 核心模块
│   │   ├── __init__.py
│   │   ├── vectorizer.py         # 向量化模块
│   │   ├── similarity.py         # 相似度计算
│   │   ├── family_tree.py        # 家族树构建
│   │   ├── report_generator.py   # 报告生成
│   │   ├── lineage_tracer.py     # 血缘溯源
│   │   ├── anomaly_detector.py   # 异常检测
│   │   ├── batch_processor.py    # 批量处理
│   │   ├── benchmark.py          # 性能基准
│   │   └── performance_utils.py  # 性能优化工具
│   └── ts/                       # TypeScript CLI
│       ├── index.ts              # 主入口
│       ├── commands/             # 命令实现
│       │   ├── analyze.ts
│       │   ├── visualize.ts
│       │   ├── export.ts
│       │   ├── trace.ts
│       │   └── config.ts
│       ├── types/                # 类型定义
│       │   └── index.ts
│       ├── utils/                # 工具函数
│       │   └── index.ts
│       └── templates/            # HTML 模板
│           └── family_tree_d3.html
├── templates/                    # Jinja2 模板
│   └── report_template.html
├── data/                         # 示例数据
│   ├── sample_records.json
│   ├── copied_records.json
│   └── mixed_records.json
├── tests/                        # 测试文件
│   ├── test_vectorizer.py
│   ├── test_similarity.py
│   ├── test_family_tree.py
│   ├── test_report_generator.py
│   ├── test_lineage_tracer.py
│   ├── test_anomaly_detector.py
│   ├── test_batch_processor.py
│   ├── test_benchmark.py
│   ├── test_performance_utils.py
│   └── integration/
│       └── test_full_pipeline.py
├── config.yaml                   # 配置文件
├── package.json                  # Node.js 依赖
├── tsconfig.json                 # TypeScript 配置
├── requirements.txt             # Python 依赖
└── .env.example                 # 环境变量示例
```

---

## 性能特性

### 计算复杂度

| 模块 | 时间复杂度 | 空间复杂度 |
|------|-----------|-----------|
| TF-IDF 向量化 | O(n × d) | O(n × d) |
| 相似度计算 | O(n² × d) | O(n²) |
| 贪心树构建 | O(n² log n) | O(n) |
| 层次聚类 | O(n² log n) | O(n²) |

其中：
- n = 病历数量
- d = 向量维度

### 内存优化

- 使用 scipy 稀疏矩阵存储 TF-IDF 向量
- 批量处理模式分批加载数据
- 生成器模式避免一次性加载

### 并行计算

- multiprocessing 支持多进程相似度计算
- 可配置并行 worker 数量
