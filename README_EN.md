# EMR DNA Lineage Tracker

A text-style vector-based tool for tracking similarity relationships between medical records, constructing "family trees" of medical records, detecting batch copy-paste behaviors, and outputting lineage reports with the most suspicious record ancestors.

## Project Overview

This tool analyzes electronic medical record (EMR) text writing characteristics using text-style vector technology, identifies similarity relationships between records, and constructs "lineage family trees" to detect suspected batch copy-paste anomalies. Applicable to medical record quality control, medical insurance audit, and hospital internal audit scenarios.

## Tech Stack

- **Python**: NLP/Data processing core modules
  - scikit-learn: TF-IDF vectorization
  - sentence-transformers: Sentence embeddings
  - networkx: Graph structures and family tree construction
  - jinja2: Report template rendering

- **TypeScript/Node.js**: CLI interactive interface
  - commander: Command-line framework
  - d3.js: Lineage visualization
  - js-yaml: Configuration file parsing

## Core Features

### 1. Text Style Vector Extraction
- TF-IDF vectorization (based on term frequency and document frequency)
- Sentence-BERT sentence embeddings (based on pre-trained models)
- Supports method switching and custom configuration

### 2. Similarity Calculation
- Cosine similarity
- Euclidean distance
- Jaccard similarity
- Batch similarity matrix computation

### 3. Family Tree Construction
- Hierarchical clustering algorithm
- Greedy family tree construction
- Minimum Spanning Tree (MST) algorithm
- Multi-level lineage tracking (supporting multiple parent nodes)

### 4. Lineage Report Generation
- JSON complete report
- HTML visualization report (D3.js force-directed graph)
- Text format report
- Traceability analysis (tracking ancestors/descendants)
- Anomaly detection (large families, time anomalies, circular references)

### 5. CLI Tools
- `analyze`: Execute complete lineage analysis
- `visualize`: Generate lineage tree visualization
- `export`: Export analysis results (JSON/CSV/Markdown)
- `trace`: Trace the lineage chain of a specific medical record
- `config`: View and modify configuration

## Quick Start

### Install Dependencies

```bash
# Python dependencies
pip install -r requirements.txt

# Node.js dependencies
npm install

# Compile TypeScript
npx tsc
```

### Basic Usage

```bash
# Analyze medical record data
node dist/index.js analyze --input data/sample_records.json --output reports/

# Generate visualization
node dist/index.js visualize --tree reports/family_tree.json --format html

# Export report
node dist/index.js export --tree reports/family_tree.json --format markdown --output report.md
```

### Example Output

#### Analysis Result Summary

```
========================================
   EMR DNA Lineage Tracker - Analysis Process
========================================

【1/4】 Step 1: Vectorizing medical record text...
    Input: data/copied_records.json
    ✓ Vectorization complete

【2/4】 Step 2: Computing similarity matrix...
    Threshold: 0.8
    ✓ Similarity matrix generated

【3/4】 Step 3: Constructing lineage family tree...
    Method: Greedy algorithm
    ✓ Lineage family tree constructed

【4/4】 Step 4: Generating lineage report...
    Format: JSON, HTML, Text
    ✓ Lineage report generated

========================================
          Lineage Analysis Results Summary
========================================
  Total records:     5
  Number of families:     4
  Max depth:     1
  Max generations:     4
----------------------------------------
  Family size distribution:
    - copied_001: 2 records
    - copied_003: 1 record
    - copied_004: 1 record
    - copied_005: 1 record
========================================
```

#### Lineage Tree Text Visualization

```
═══════════════════════════════════════════════════════════════════════
                        EMR DNA Lineage Tree - Text Visualization
═══════════════════════════════════════════════════════════════════════

Total records: 5
Number of families: 4
Max depth: 1
Max generations: 4

───────────────────────────────────────────────────────────────────────

【Family 1】 Ancestor: copied_001 (2 records)
───────────────────────────────────────────────────────────────────────
└── copied_002 [Generation 1] (depth 1) [Similarity: 100.0%]

【Family 2】 Ancestor: copied_003 (1 record)
───────────────────────────────────────────────────────────────────────

【Family 3】 Ancestor: copied_004 (1 record)
───────────────────────────────────────────────────────────────────────

【Family 4】 Ancestor: copied_005 (1 record)
───────────────────────────────────────────────────────────────────────

───────────────────────────────────────────────────────────────────────
Legend:
  ├──/└──  Parent-child relationship
  [Generation X]      Lineage generation
  (depth X)      Node depth
  [Similarity:X%]  Similarity with parent node
  [Multi-source:...]   Multiple parent nodes (multi-source copy)
  [Merge point]     Two family fusion point
  [Dilution:X%]    Lineage dilution

═══════════════════════════════════════════════════════════════════════
```

## Command Line Usage

### Global Options

| Option | Description |
|------|------|
| `-V, --version` | Output version number |
| `-c, --config <path>` | Specify configuration file path |
| `-v, --verbose` | Output detailed logs |
| `-q, --quiet` | Output only critical information |
| `-l, --log-file <path>` | Specify log output file |

### analyze Command

```bash
node dist/index.js analyze [options]

Options:
  -i, --input <path>       Input file or directory path
  -m, --method <method>    Vectorization method (tfidf, sentence-bert)
  -t, --threshold <value>  Similarity threshold (default 0.8)
  -o, --output <path>      Output directory (default reports)
  --batch-size <size>      Batch processing size (default 100)
  --parallel               Enable parallel computation
```

### visualize Command

```bash
node dist/index.js visualize [options]

Options:
  -t, --tree <path>      Lineage tree JSON file path
  -f, --format <format>  Output format (text, html, json)
  -o, --output <path>    Output file path
```

### export Command

```bash
node dist/index.js export [options]

Options:
  -t, --tree <path>      Lineage tree JSON file path
  -f, --format <format>  Export format (json, csv, markdown)
  -o, --output <path>    Output file path
```

### trace Command

```bash
node dist/index.js trace [options]

Options:
  -t, --tree <path>      Lineage tree JSON file path
  -i, --id <id>          Medical record ID
  -d, --direction <dir>  Trace direction (ancestors, descendants, both)
  -o, --output <path>    Output file path
```

## Directory Structure

```
emr-dna-lineage-tracker/
├── src/
│   ├── python/          # Python core modules
│   │   ├── vectorizer.py         # Vectorization module
│   │   ├── similarity.py         # Similarity calculation
│   │   ├── family_tree.py        # Family tree construction
│   │   ├── report_generator.py   # Report generation
│   │   ├── lineage_tracer.py     # Lineage tracing
│   │   ├── anomaly_detector.py   # Anomaly detection
│   │   ├── batch_processor.py    # Batch processing
│   │   ├── benchmark.py          # Performance benchmarking
│   │   └── performance_utils.py  # Performance optimization utilities
│   └── ts/              # TypeScript CLI
│       ├── index.ts              # Main entry point
│       ├── commands/              # Command implementations
│       ├── types/                 # Type definitions
│       ├── utils/                 # Utility functions
│       └── templates/             # HTML templates
├── data/                # Sample data
│   ├── sample_records.json   # Original sample medical records (10)
│   ├── copied_records.json   # Copied records (5)
│   ├── mixed_records.json    # Mixed style records (5)
│   └── readme.md             # Dataset description
├── templates/           # Jinja2 templates
├── tests/               # Test files
├── config.yaml          # Configuration file
├── USAGE.md             # Detailed CLI documentation
├── EXAMPLES.md          # Complete example scenarios
├── ARCHITECTURE.md      # System architecture documentation
├── FAQ.md               # Frequently asked questions
└── README.md
```

## Use Cases

- **Medical Record Quality Control**: Detect batch copy-paste anomalies in medical records
- **Medical Insurance Audit**: Assist in identifying suspicious medical record similarities
- **Hospital Internal Audit**: Trace medical record origins and modification history
- **Teaching and Research**: Analyze medical record writing style propagation

## Sample Data

| File | Quantity | Description |
|------|------|------|
| `sample_records.json` | 10 | Medical records independently written by different departments |
| `copied_records.json` | 5 | Clearly copied from sample_records |
| `mixed_records.json` | 5 | Different expressions but similar content |

## Configuration File

Default configuration file `config.yaml`:

```yaml
threshold: 0.8              # Similarity threshold
vectorizer: tfidf           # Vectorization method
similarity: cosine          # Similarity calculation method
tree_builder: greedy         # Family tree construction method
report_format: all          # Report format
output_dir: reports         # Output directory
log_level: info             # Log level
```

## Notes

- This tool is for auxiliary analysis only; final judgment requires manual review
- High similarity does not equal plagiarism; business context must be considered
- It is recommended to use desensitized data for analysis

## Related Documentation

- [USAGE.md](USAGE.md) - Detailed CLI documentation
- [EXAMPLES.md](EXAMPLES.md) - Complete example scenarios
- [ARCHITECTURE.md](ARCHITECTURE.md) - System architecture documentation
- [FAQ.md](FAQ.md) - Frequently asked questions

---

## Support the Author

If you find this project helpful, feel free to buy me a coffee! ☕

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Chain | Address |
|-------|---------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
