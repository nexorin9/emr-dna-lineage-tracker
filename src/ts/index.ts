/**
 * 病历DNA血缘追踪器 - CLI 主入口
 */

import { Command } from 'commander';
import * as fs from 'fs';
import * as path from 'path';
import * as yaml from 'js-yaml';

// 导入工具函数
import * as utils from './utils';

/**
 * 日志级别
 */
enum LogLevel {
  ERROR = 0,
  WARN = 1,
  INFO = 2,
  DEBUG = 3,
}

let currentLogLevel = LogLevel.INFO;
let logFile: string | null = null;

/**
 * 日志记录
 */
function log(level: LogLevel, message: string, ...args: unknown[]): void {
  if (level > currentLogLevel) {
    return;
  }

  const timestamp = new Date().toISOString();
  const levelName = ['ERROR', 'WARN', 'INFO', 'DEBUG'][level];
  const formattedMessage = `${timestamp} [${levelName}] ${message} ${args.length > 0 ? JSON.stringify(args) : ''}`;

  // 输出到控制台
  if (level === LogLevel.ERROR) {
    console.error(formattedMessage);
  } else if (level === LogLevel.WARN) {
    console.warn(formattedMessage);
  } else if (level === LogLevel.INFO) {
    console.log(formattedMessage);
  } else {
    console.debug(formattedMessage);
  }

  // 输出到日志文件
  if (logFile) {
    try {
      fs.appendFileSync(logFile, formattedMessage + '\n', 'utf-8');
    } catch {
      // ignore
    }
  }
}

const logger = {
  error: (msg: string, ...args: unknown[]) => log(LogLevel.ERROR, msg, ...args),
  warn: (msg: string, ...args: unknown[]) => log(LogLevel.WARN, msg, ...args),
  info: (msg: string, ...args: unknown[]) => log(LogLevel.INFO, msg, ...args),
  debug: (msg: string, ...args: unknown[]) => log(LogLevel.DEBUG, msg, ...args),
};

/**
 * 加载配置文件
 */
interface Config {
  threshold: number;
  method: string;
  vectorizer: string;
  similarity: string;
  tree_builder: string;
  report_format: string;
  output_dir: string;
  data_dir: string;
  log_level: string;
}

function loadConfig(configPath?: string): Config {
  const defaultConfig: Config = {
    threshold: 0.8,
    method: 'greedy',
    vectorizer: 'tfidf',
    similarity: 'cosine',
    tree_builder: 'greedy',
    report_format: 'json',
    output_dir: 'reports',
    data_dir: 'data',
    log_level: 'info',
  };

  let config = { ...defaultConfig };

  // 从默认配置文件加载
  const defaultConfigPaths = [
    path.join(process.cwd(), 'config.yaml'),
    path.join(process.cwd(), 'config.yml'),
  ];

  for (const configPath of defaultConfigPaths) {
    if (fs.existsSync(configPath)) {
      try {
        const fileContent = fs.readFileSync(configPath, 'utf-8');
        const yamlConfig = yaml.load(fileContent) as Record<string, unknown>;
        config = { ...config, ...yamlConfig } as Config;
        logger.debug(`Loaded config from ${configPath}`);
        break;
      } catch (e) {
        logger.warn(`Failed to load config from ${configPath}: ${e}`);
      }
    }
  }

  // 从自定义配置文件加载
  if (configPath && fs.existsSync(configPath)) {
    try {
      const fileContent = fs.readFileSync(configPath, 'utf-8');
      const yamlConfig = yaml.load(fileContent) as Record<string, unknown>;
      config = { ...config, ...yamlConfig } as Config;
      logger.debug(`Loaded custom config from ${configPath}`);
    } catch (e) {
      logger.warn(`Failed to load custom config from ${configPath}: ${e}`);
    }
  }

  // 从环境变量加载
  if (process.env.EMR_DNA_THRESHOLD) {
    config.threshold = parseFloat(process.env.EMR_DNA_THRESHOLD);
  }
  if (process.env.EMR_DNA_METHOD) {
    config.method = process.env.EMR_DNA_METHOD;
  }
  if (process.env.EMR_DNA_LOG_LEVEL) {
    config.log_level = process.env.EMR_DNA_LOG_LEVEL;
  }

  return config;
}

/**
 * 设置日志级别
 */
function setLogLevel(level: string): void {
  switch (level.toLowerCase()) {
    case 'error':
      currentLogLevel = LogLevel.ERROR;
      break;
    case 'warn':
      currentLogLevel = LogLevel.WARN;
      break;
    case 'info':
      currentLogLevel = LogLevel.INFO;
      break;
    case 'debug':
      currentLogLevel = LogLevel.DEBUG;
      break;
    default:
      currentLogLevel = LogLevel.INFO;
  }
}

/**
 * 全局错误处理
 */
function setupGlobalErrorHandlers(): void {
  process.on('uncaughtException', (error) => {
    logger.error('Uncaught Exception:', error.message, error.stack);
    process.exit(1);
  });

  process.on('unhandledRejection', (reason, promise) => {
    logger.error('Unhandled Rejection at:', promise, 'reason:', reason);
    process.exit(1);
  });
}

/**
 * 解析命令行全局选项（优先于配置加载）
 */
function parseGlobalOptions(): { configPath?: string; verbose?: boolean; quiet?: boolean; logFile?: string } {
  const opts: { configPath?: string; verbose?: boolean; quiet?: boolean; logFile?: string } = {};
  const args = process.argv.slice(2);

  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === '-c' || arg === '--config') {
      opts.configPath = args[i + 1];
      i++;
    } else if (arg === '-v' || arg === '--verbose') {
      opts.verbose = true;
    } else if (arg === '-q' || arg === '--quiet') {
      opts.quiet = true;
    } else if (arg === '-l' || arg === '--log-file') {
      opts.logFile = args[i + 1];
      i++;
    }
  }

  return opts;
}

/**
 * 创建主命令
 */
function createMainCommand(): Command {
  const program = new Command();

  program
    .name('emr-dna')
    .description('病历DNA血缘追踪器 - 用文本风格向量追踪病历间的相似度关系')
    .version('1.0.0')
    .hook('preAction', (thisCommand) => {
      // 全局选项在每个命令执行前处理
      const opts = thisCommand.opts();
      if (opts.verbose) {
        currentLogLevel = LogLevel.DEBUG;
      }
      if (opts.quiet) {
        currentLogLevel = LogLevel.ERROR;
      }
      if (opts.logFile) {
        logFile = opts.logFile;
      }
    });

  return program;
}

/**
 * 创建全局选项
 */
function addGlobalOptions(command: Command): Command {
  return command
    .option('-c, --config <path>', '指定配置文件路径')
    .option('-v, --verbose', '输出详细日志', false)
    .option('-q, --quiet', '只输出关键信息', false)
    .option('-l, --log-file <path>', '指定日志输出文件');
}

/**
 * 注册子命令
 */
function registerCommands(program: Command, config: Config): void {
  // 导入子命令
  const { createAnalyzeCommand } = require('./commands/analyze');
  const { createVisualizeCommand } = require('./commands/visualize');
  const { createExportCommand } = require('./commands/export');

  // Analyze 命令
  const analyzeCommand = createAnalyzeCommand();

  // Visualize 命令
  const visualizeCommand = createVisualizeCommand();

  // Export 命令
  const exportCommand = createExportCommand();

  // Trace 命令
  const traceCommand = new Command('trace');
  traceCommand
    .description('追踪特定病历的完整血缘链')
    .option('-t, --tree <path>', '血缘树 JSON 文件路径', 'reports/family_tree.json')
    .option('-i, --id <id>', '病历 ID')
    .option('-d, --direction <dir>', '追踪方向 (ancestors, descendants, both)', 'both')
    .option('-o, --output <path>', '输出文件路径')
    .action(async (options) => {
      logger.info('Starting trace command...');
      logger.info(`Tree: ${options.tree}`);
      logger.info(`Record ID: ${options.id}`);
      logger.info(`Direction: ${options.direction}`);

      // 后续任务会实现具体逻辑
      console.log('\n[INFO] Trace command placeholder - full implementation in Task 12');
      console.log('Expected behavior: Trace lineage chain for specific record');
    });

  // Config 命令
  const configCommand = new Command('config');
  configCommand
    .description('查看或修改配置')
    .option('-s, --show', '显示当前配置', false)
    .option('-g, --get <key>', '获取配置项值')
    .action(async (options) => {
      if (options.show) {
        console.log('\nCurrent Configuration:');
        console.log(yaml.dump(config));
      } else if (options.get) {
        const key = options.get as keyof Config;
        console.log(`${key}: ${config[key]}`);
      }
    });

  // Help 命令
  const helpCommand = new Command('help');
  helpCommand
    .description('显示帮助信息')
    .action(() => {
      program.help();
    });

  program.addCommand(analyzeCommand);
  program.addCommand(visualizeCommand);
  program.addCommand(exportCommand);
  program.addCommand(traceCommand);
  program.addCommand(configCommand);
  program.addCommand(helpCommand);
}

/**
 * 主函数
 */
async function main(): Promise<void> {
  // 设置全局错误处理
  setupGlobalErrorHandlers();

  // 优先解析全局选项（用于确定配置文件路径）
  const globalOpts = parseGlobalOptions();

  // 应用命令行全局选项到日志设置（优先于配置文件）
  if (globalOpts.verbose) {
    currentLogLevel = LogLevel.DEBUG;
  }
  if (globalOpts.quiet) {
    currentLogLevel = LogLevel.ERROR;
  }
  if (globalOpts.logFile) {
    logFile = globalOpts.logFile;
  }

  // 创建主命令
  const program = createMainCommand();

  // 添加全局选项
  addGlobalOptions(program);

  // 加载配置（优先级：命令行 --config > 环境变量 > 默认 config.yaml > 内置默认值）
  const config = loadConfig(globalOpts.configPath);

  // 如果环境变量指定了日志级别，覆盖配置文件设置
  if (process.env.EMR_DNA_LOG_LEVEL) {
    setLogLevel(process.env.EMR_DNA_LOG_LEVEL);
  }

  // 注册子命令
  registerCommands(program, config);

  // 解析命令行参数
  await program.parseAsync(process.argv);

  // 如果没有提供任何命令，显示帮助
  if (process.argv.length === 2) {
    program.help();
  }
}

// 执行主函数
main().catch((error) => {
  logger.error('Fatal error:', error);
  process.exit(1);
});

// 导出供测试使用
export { main, createMainCommand, loadConfig };
