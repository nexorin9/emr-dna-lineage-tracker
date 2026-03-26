# 示例数据集说明

本目录包含用于测试病历DNA血缘追踪器的示例数据集。

## 文件说明

### sample_records.json - 原始样本病历（10份）

包含10份由不同科室医生独立书写的模拟病历，涵盖：

| ID | 科室 | 内容描述 |
|----|------|----------|
| sample_001 | 呼吸内科 | 慢性阻塞性肺疾病（COPD）|
| sample_002 | 消化内科 | 胃溃疡 |
| sample_003 | 血液科 | 缺铁性贫血 |
| sample_004 | 心内科 | 心房颤动、高血压 |
| sample_005 | 神经内科 | 急性脑梗死 |
| sample_006 | 内分泌科 | 2型糖尿病 |
| sample_007 | 骨科 | 桡骨远端骨折 |
| sample_008 | 普外科 | 急性化脓性阑尾炎 |
| sample_009 | 泌尿外科 | 良性前列腺增生 |
| sample_010 | 肿瘤科 | 右肺腺癌 |

**预期血缘关系**：各病历独立书写，无明显血缘关联。

### copied_records.json - 复制病历（5份）

包含5份明显复制自 `sample_records.json` 的病历：

| ID | 复制来源 | 复制类型 |
|----|----------|----------|
| copied_001 | sample_001 | 完全复制 |
| copied_002 | sample_001 | 完全复制 |
| copied_003 | sample_002 | 完全复制 |
| copied_004 | sample_003 | 完全复制 |
| copied_005 | sample_001 + sample_004 | 混合复制 |

**预期血缘关系**：
- copied_001、copied_002 → sample_001（父子关系）
- copied_003 → sample_002（父子关系）
- copied_004 → sample_003（父子关系）
- copied_005 → sample_001 和 sample_004（多父节点血缘）

### mixed_records.json - 混合风格病历（5份）

包含5份由不同医生独立书写但采用相近医学术语和表达习惯的病历：

| ID | 科室 | 内容描述 |
|----|------|----------|
| mixed_001 | 呼吸内科 | COPD（与sample_001内容相近但表述不同）|
| mixed_002 | 消化内科 | 胃溃疡（与sample_002内容相近但表述不同）|
| mixed_003 | 血液科 | 缺铁性贫血（与sample_003内容相近但表述不同）|
| mixed_004 | 心内科 | 房颤+高血压（与sample_004内容相近但表述不同）|
| mixed_005 | 神经内科 | 脑梗死（与sample_005内容相近但表述不同）|

**预期血缘关系**：
- 这些病历与 `sample_records.json` 中的对应病历存在内容相似性
- 但文本风格向量应能区分出它们是独立书写而非复制
- 可能被识别为「远亲」或「同科室相似表达」，而非直接血缘

## 测试场景

### 场景1：正常独立病历分析
```bash
node dist/index.js analyze --input data/sample_records.json --output output/
```
预期：10个独立家族，无明显复制关系

### 场景2：复制检测
```bash
node dist/index.js analyze --input data/copied_records.json --output output/
```
预期：检测到与 sample_records 的血缘关系，正确识别复制来源

### 场景3：完整血缘分析
```bash
# 将所有数据合并分析
cat data/sample_records.json data/copied_records.json data/mixed_records.json > data/all_records.json
node dist/index.js analyze --input data/all_records.json --output output/
```
预期：构建完整血缘树，识别出独立病历、部分复制和完全复制的病历

### 场景4：可视化血缘关系
```bash
node dist/index.js visualize --tree output/family_tree.json --format html --output output/lineage.html
```

## 数据格式

所有JSON文件均采用以下格式：

```json
[
  {
    "id": "病历唯一标识符",
    "department": "科室（可选）",
    "text": "病历文本内容",
    "copied_from": "复制来源ID（仅copied_records.json）",
    "note": "备注（可选）"
  }
]
```

## 血缘关系预期图谱

```
sample_001 ──┬── copied_001
             └── copied_002
                    │
sample_004 ──┬── copied_005（多源）
             │
sample_002 ─── copied_003
sample_003 ─── copied_004

mixed_001 ~ sample_001（远亲/相似表达）
mixed_002 ~ sample_002
mixed_003 ~ sample_003
mixed_004 ~ sample_004
mixed_005 ~ sample_005
```

注：`~` 表示内容相似但非直接复制，可能被识别为独立分支或「风格相似但非同源」
