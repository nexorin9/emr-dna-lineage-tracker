# 病历DNA血缘追踪器 - 常见问题

## 目录

- [基础问题](#基础问题)
- [安装与配置](#安装与配置)
- [使用方法](#使用方法)
- [性能与优化](#性能与优化)
- [结果解读](#结果解读)
- [故障排除](#故障排除)

---

## 基础问题

### Q1: 什么是"病历DNA血缘追踪"？

病历DNA血缘追踪是通过分析病历文本的书写风格特征，计算病历之间的相似度，构建类似家族树的"血缘关系图"，从而发现疑似批量复制粘贴的异常行为。

**核心原理**：
- 不同医生有不同的书写习惯（用词、标点、格式）
- 复制病历时，这些风格特征会保留
- 通过向量相似度识别"风格相似"的病历

---

### Q2: 相似度高是否等于抄袭？

**不一定**。相似度高可能由以下原因造成：

| 原因 | 说明 |
|------|------|
| 真实复制 | 直接复制粘贴病历 |
| 模板套用 | 使用固定模板，填充部分内容 |
| 医学术语 | 相同疾病使用相似标准表述 |
| 科室惯例 | 同科室有相似的表达习惯 |

**建议**：相似度检测应作为辅助手段，最终判断需结合业务场景和人工复核。

---

### Q3: 支持哪些类型的数据输入？

当前支持 JSON 格式的病历数据：

```json
[
  {
    "id": "病历唯一标识",
    "department": "科室（可选）",
    "text": "病历文本内容",
    "timestamp": "时间戳（可选）",
    "note": "备注（可选）"
  }
]
```

---

## 安装与配置

### Q4: 安装失败怎么办？

**常见错误及解决方案**：

| 错误信息 | 解决方案 |
|----------|----------|
| `Python version not supported` | 确保 Python 3.10+：`python --version` |
| `pip: command not found` | 使用 `python -m pip` 或安装 pip |
| `npm: command not found` | 安装 Node.js 16+ |
| `tsc: command not found` | 运行 `npm install` 安装依赖 |

**详细安装步骤**：

```bash
# 1. 克隆项目
git clone <repository-url>
cd emr-dna-lineage-tracker

# 2. 安装 Python 依赖
pip install -r requirements.txt

# 3. 安装 Node.js 依赖
npm install

# 4. 编译 TypeScript
npx tsc

# 5. 验证安装
node dist/index.js --version
```

---

### Q5: 如何配置 OpenAI API 用于 LLM 叙述生成？

LLM 叙述生成为可选功能，默认关闭。

**启用步骤**：

```bash
# 1. 复制环境变量示例
cp .env.example .env

# 2. 编辑 .env 文件，填入您的 API Key
OPENAI_API_KEY=sk-your-api-key-here
MODEL_NAME=gpt-3.5-turbo

# 3. 在代码中设置 USE_LLM=true 或使用相关选项
```

**注意**：LLM 生成依赖外部 API，可能产生费用。

---

### Q6: 配置文件优先级是怎样的？

```
命令行参数 > 环境变量 > config.yaml > 默认值
```

**示例**：

```bash
# 命令行设置的值优先
node dist/index.js analyze --threshold 0.9

# 环境变量
export THRESHOLD=0.85

# 配置文件 config.yaml
threshold: 0.8

# 默认值
threshold: 0.8
```

---

## 使用方法

### Q7: 如何选择向量化方法？

| 方法 | 适用场景 | 优缺点 |
|------|----------|--------|
| `tfidf` | 大多数场景 | 快速、省资源，对中文效果好 |
| `sentence-bert` | 需要语义理解 | 更准确，但需要更多资源 |

**推荐**：
- 通用场景：使用 `tfidf`（默认）
- 同义词较多时：使用 `sentence-bert`

---

### Q8: 如何调整相似度阈值？

阈值范围 0-1，值越高越严格。

```bash
# 高敏感度（更多相似对）
node dist/index.js analyze --threshold 0.7

# 默认（平衡）
node dist/index.js analyze --threshold 0.8

# 低敏感度（更少相似对）
node dist/index.js analyze --threshold 0.9
```

**阈值选择建议**：
- 初步分析：使用默认值 0.8
- 减少误报：提高到 0.85-0.9
- 全面排查：降低到 0.75-0.8

---

### Q9: 如何处理大批量数据？

```bash
# 使用批量处理模式
node dist/index.js analyze \
    --input data/large_dataset.json \
    --batch-size 500 \
    --parallel
```

**内存优化建议**：
- 减小 `--batch-size` 值
- 使用 `--parallel` 启用多进程
- 确保有足够的系统内存（建议 8GB+）

---

### Q10: 可以集成到现有系统吗？

是的，支持命令行调用和 Python 模块调用。

**Python 模块调用**：

```python
from src.python.vectorizer import VectorizerFactory
from src.python.similarity import SimilarityFactory
from src.python.family_tree import TreeBuilderFactory

# 向量化
vectorizer = VectorizerFactory.create('tfidf')
vectors = vectorizer.fit_transform(texts)

# 相似度计算
similarity = SimilarityFactory.create('cosine')
matrix = similarity.compute_matrix(vectors)

# 构建家族树
builder = TreeBuilderFactory.create('greedy')
tree = builder.build(matrix, record_ids)
```

---

## 性能与优化

### Q11: 分析速度很慢怎么办？

**优化方案**：

| 问题 | 解决方案 |
|------|----------|
| 数据量大 | 启用 `--batch-size` 和 `--parallel` |
| 使用 sentence-bert | 改用 `--method tfidf` |
| 多次分析相同数据 | 保留 `.temp/` 目录的中间文件 |

**基准测试**：

```bash
python -m src.python.benchmark --size 50 --no-save
```

---

### Q12: 内存不足怎么解决？

```bash
# 1. 减小批处理大小
node dist/index.js analyze --input data/large.json --batch-size 50

# 2. 使用稀疏矩阵（自动启用）
# 确保安装 scipy: pip install scipy

# 3. 分批处理
# 将大文件拆分为多个小文件
split -l 1000 large_dataset.json part_
```

---

### Q13: 如何提升检测准确性？

1. **使用更多文本特征**：
   - 包含完整的病历内容
   - 避免截断或匿名化处理

2. **选择合适的阈值**：
   - 根据业务场景调整
   - 参考异常检测报告

3. **使用更高级的向量化**：
   ```bash
   node dist/index.js analyze --method sentence-bert
   ```

---

## 结果解读

### Q14: 血缘报告中的"代数"是什么？

代数表示病历在血缘链中的层级：

```
祖先（代 0）
    │
    ├── 子（代 1）
    │    │
    │    └── 孙子（代 2）
    │
    └── 子（代 1）
```

- 代数 0：原始病历（根节点）
- 代数 1：直接复制自代 0 的病历
- 代数 2：复制自代 1 的病历

---

### Q15: "血缘稀释度"是什么意思？

血缘稀释度表示经过多代复制后，相似度的衰减程度。

```
稀释度 = 0.95 ^ 代数

- 代 0: 100%
- 代 1: 95%
- 代 2: 90%
- 代 3: 86%
```

**作用**：帮助识别深层复制关系，即使相似度不是特别高。

---

### Q16: 如何理解异常检测结果？

| 异常类型 | 说明 | 建议 |
|----------|------|------|
| `large_family` | 家族成员过多 | 检查是否有模板滥用 |
| `deep_lineage` | 血缘链过深 | 核实复制代数是否合理 |
| `time_inversion` | 时间倒置 | 检查数据时间戳是否正确 |
| `cycle_reference` | 循环引用 | 报告技术问题 |

---

### Q17: 相似度 100% 是否一定有问题？

不一定。可能原因：

1. **数据相同**：两份病历确实内容相同
2. **模板相同**：使用相同模板生成
3. **时间戳错误**：数据收集时出现问题

**建议**：检查原始数据和业务场景。

---

## 故障排除

### Q18: 报错 `Python module not found`

**原因**：Python 路径配置错误

**解决**：

```bash
# 检查 Python 路径
which python
python --version

# 在 config.yaml 中设置正确的路径
python_path: /usr/bin/python3

# 或使用环境变量
export PYTHON_PATH=/usr/bin/python3
```

---

### Q19: 报错 `TF-IDF vectorization failed`

**可能原因**：
- 输入文本为空
- 数据格式错误

**解决**：

```bash
# 检查数据格式
cat data/sample_records.json | jq '.[0]'

# 确保 text 字段存在且非空
```

---

### Q20: HTML 报告无法打开

**原因**：浏览器安全策略阻止本地文件

**解决**：
1. 使用 `--output` 指定绝对路径
2. 使用 HTTP 服务器打开：
   ```bash
   python -m http.server 8000
   # 然后访问 http://localhost:8000/reports/
   ```

---

### Q21: 分析结果与预期不符

**排查步骤**：

1. **检查数据质量**：
   ```bash
   # 查看原始数据
   cat data/sample_records.json | jq '.[] | .id, .text' | head -20
   ```

2. **调整阈值**：
   ```bash
   # 降低阈值
   node dist/index.js analyze --threshold 0.7

   # 升高阈值
   node dist/index.js analyze --threshold 0.9
   ```

3. **检查日志**：
   ```bash
   node dist/index.js --verbose analyze --input data/test.json
   ```

4. **使用不同方法**：
   ```bash
   # 尝试 sentence-bert
   node dist/index.js analyze --method sentence-bert
   ```

---

### Q22: 批量处理中断后如何恢复？

系统支持检查点机制：

```bash
# 继续上次的分析
node dist/index.js analyze \
    --input data/large_dataset.json \
    --output reports/ \
    --checkpoint reports/.checkpoint.json
```

**注意**：确保使用相同的输出目录。

---

### Q23: 如何获取技术支持？

1. **查看文档**：
   - `README.md` - 项目说明
   - `USAGE.md` - 命令行使用
   - `EXAMPLES.md` - 完整示例
   - `ARCHITECTURE.md` - 系统架构

2. **运行测试**：
   ```bash
   pytest tests/ -v
   ```

3. **报告问题**：
   - 提交 GitHub Issue
   - 附上错误日志和复现步骤
