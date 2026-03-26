# 病历DNA血缘追踪器

用文本风格向量追踪病历间的相似度关系，构建病历家族树，发现批量复制粘贴行为，输出血缘报告和最可疑的病历祖先。

## 项目概述

本工具通过文本风格向量技术，分析电子病历（EMR）文本的书写特征，识别病历之间的相似度关系，构建"血缘家族树"，从而发现疑似批量复制粘贴的异常行为。适用于病案质控、医保审核、医院内部审计等场景。

## 技术栈

- **Python**：NLP/数据处理核心模块
  - scikit-learn：TF-IDF 向量化
  - sentence-transformers：句子嵌入
  - networkx：图结构与家族树构建
  - jinja2：报告模板渲染

- **TypeScript/Node.js**：CLI 交互界面
  - commander：命令行框架
  - d3.js：血缘可视化
  - js-yaml：配置文件解析

## 核心功能

### 1. 文本风格向量提取
- TF-IDF 向量化（基于词频和文档频率）
- Sentence-BERT 句子嵌入（基于预训练模型）
- 支持方法切换和自定义配置

### 2. 相似度计算
- 余弦相似度
- 欧氏距离
- Jaccard 相似度
- 相似度矩阵批量计算

### 3. 家族树构建
- 层次聚类算法
- 贪心家族树构建
- 最小生成树（MST）算法
- 多层级血缘追踪（支持多父节点）

### 4. 血缘报告生成
- JSON 完整报告
- HTML 可视化报告（D3.js 力导向图）
- 文本格式报告
- 溯源分析（追踪祖先/后代）
- 异常检测（超大家族、时间异常、循环引用）

### 5. CLI 工具
- `analyze`：执行完整血缘分析
- `visualize`：生成血缘树可视化
- `export`：导出分析结果（JSON/CSV/Markdown）
- `trace`：追踪特定病历的血缘链
- `config`：查看和修改配置

## 快速开始

### 安装依赖

```bash
# Python 依赖
pip install -r requirements.txt

# Node.js 依赖
npm install

# 编译 TypeScript
npx tsc
```

### 基本用法

```bash
# 分析病历数据
node dist/index.js analyze --input data/sample_records.json --output reports/

# 生成可视化
node dist/index.js visualize --tree reports/family_tree.json --format html

# 导出报告
node dist/index.js export --tree reports/family_tree.json --format markdown --output report.md
```

### 示例输出

#### 分析结果摘要

```
========================================
   病历DNA血缘追踪器 - 分析流程
========================================

【1/4】 步骤1: 向量化病历文本...
    输入: data/copied_records.json
    ✓ 向量化完成

【2/4】 步骤2: 计算相似度矩阵...
    阈值: 0.8
    ✓ 相似度矩阵已生成

【3/4】 步骤3: 构建血缘家族树...
    方法: 贪心算法
    ✓ 血缘家族树已构建

【4/4】 步骤4: 生成血缘报告...
    格式: JSON, HTML, Text
    ✓ 血缘报告已生成

========================================
          血缘分析结果摘要
========================================
  病历总数:     5
  家族数量:     4
  最大深度:     1
  最大代数:     4
----------------------------------------
  家族规模分布:
    - copied_001: 2 个病历
    - copied_003: 1 个病历
    - copied_004: 1 个病历
    - copied_005: 1 个病历
========================================
```

#### 血缘树文本可视化

```
═══════════════════════════════════════════════════════════════════════
                        病历DNA血缘树 - 文本可视化
═══════════════════════════════════════════════════════════════════════

病历总数: 5
家族数量: 4
最大深度: 1
最大代数: 4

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

## 命令行使用

### 全局选项

| 选项 | 说明 |
|------|------|
| `-V, --version` | 输出版本号 |
| `-c, --config <path>` | 指定配置文件路径 |
| `-v, --verbose` | 输出详细日志 |
| `-q, --quiet` | 只输出关键信息 |
| `-l, --log-file <path>` | 指定日志输出文件 |

### analyze 命令

```bash
node dist/index.js analyze [选项]

选项:
  -i, --input <path>       输入文件或目录路径
  -m, --method <method>    向量化方法 (tfidf, sentence-bert)
  -t, --threshold <value>  相似度阈值 (默认 0.8)
  -o, --output <path>      输出目录 (默认 reports)
  --batch-size <size>      批处理大小 (默认 100)
  --parallel               启用并行计算
```

### visualize 命令

```bash
node dist/index.js visualize [选项]

选项:
  -t, --tree <path>      血缘树 JSON 文件路径
  -f, --format <format>  输出格式 (text, html, json)
  -o, --output <path>    输出文件路径
```

### export 命令

```bash
node dist/index.js export [选项]

选项:
  -t, --tree <path>      血缘树 JSON 文件路径
  -f, --format <format>  导出格式 (json, csv, markdown)
  -o, --output <path>    输出文件路径
```

### trace 命令

```bash
node dist/index.js trace [选项]

选项:
  -t, --tree <path>      血缘树 JSON 文件路径
  -i, --id <id>          病历 ID
  -d, --direction <dir>  追踪方向 (ancestors, descendants, both)
  -o, --output <path>    输出文件路径
```

## 目录结构

```
emr-dna-lineage-tracker/
├── src/
│   ├── python/          # Python 核心模块
│   │   ├── vectorizer.py         # 向量化模块
│   │   ├── similarity.py         # 相似度计算
│   │   ├── family_tree.py        # 家族树构建
│   │   ├── report_generator.py   # 报告生成
│   │   ├── lineage_tracer.py     # 血缘溯源
│   │   ├── anomaly_detector.py   # 异常检测
│   │   ├── batch_processor.py    # 批量处理
│   │   ├── benchmark.py          # 性能基准
│   │   └── performance_utils.py  # 性能优化工具
│   └── ts/              # TypeScript CLI
│       ├── index.ts              # 主入口
│       ├── commands/              # 命令实现
│       ├── types/                 # 类型定义
│       ├── utils/                 # 工具函数
│       └── templates/             # HTML 模板
├── data/                # 示例数据
│   ├── sample_records.json   # 原始样本病历（10份）
│   ├── copied_records.json   # 复制病历（5份）
│   ├── mixed_records.json    # 混合风格病历（5份）
│   └── readme.md             # 数据集说明
├── templates/           # Jinja2 模板
├── tests/               # 测试文件
├── config.yaml          # 配置文件
├── USAGE.md             # 详细命令行文档
├── EXAMPLES.md          # 完整示例场景
├── ARCHITECTURE.md      # 系统架构文档
├── FAQ.md               # 常见问题
└── README.md
```

## 使用场景

- **病案质控**：发现批量复制病历的异常行为
- **医保审核**：辅助识别可疑的病历相似度
- **医院内部审计**：追溯病历来源和修改历史
- **教学与研究**：分析病历书写风格传播

## 示例数据

| 文件 | 数量 | 说明 |
|------|------|------|
| `sample_records.json` | 10份 | 不同科室独立书写的病历 |
| `copied_records.json` | 5份 | 明显复制自 sample_records |
| `mixed_records.json` | 5份 | 表述不同但内容相近 |

## 配置文件

默认配置文件 `config.yaml`：

```yaml
threshold: 0.8              # 相似度阈值
vectorizer: tfidf           # 向量化方法
similarity: cosine          # 相似度计算方法
tree_builder: greedy         # 家族树构建方法
report_format: all          # 报告格式
output_dir: reports         # 输出目录
log_level: info             # 日志级别
```

## 注意事项

- 本工具仅供辅助分析使用，最终判断需人工复核
- 相似度高不等于抄袭，需结合业务场景判断
- 建议使用脱敏数据进行分析

## 相关文档

- [USAGE.md](USAGE.md) - 详细的命令行使用文档
- [EXAMPLES.md](EXAMPLES.md) - 完整示例场景
- [ARCHITECTURE.md](ARCHITECTURE.md) - 系统架构文档
- [FAQ.md](FAQ.md) - 常见问题解答

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
