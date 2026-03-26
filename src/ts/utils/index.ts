/**
 * 工具函数模块
 */

import * as fs from 'fs';
import * as path from 'path';
import { execSync } from 'child_process';
import * as yaml from 'js-yaml';

/**
 * 读取 JSON 文件
 */
export function readJsonFile<T>(filePath: string): T {
  try {
    const content = fs.readFileSync(filePath, 'utf-8');
    return JSON.parse(content) as T;
  } catch (error) {
    throw new Error(`Failed to read JSON file ${filePath}: ${error}`);
  }
}

/**
 * 写入 JSON 文件
 */
export function writeJsonFile<T>(filePath: string, data: T, pretty = true): void {
  try {
    const dir = path.dirname(filePath);
    if (!fs.existsSync(dir)) {
      fs.mkdirSync(dir, { recursive: true });
    }
    const content = pretty ? JSON.stringify(data, null, 2) : JSON.stringify(data);
    fs.writeFileSync(filePath, content, 'utf-8');
  } catch (error) {
    throw new Error(`Failed to write JSON file ${filePath}: ${error}`);
  }
}

/**
 * 读取文本文件
 */
export function readTextFile(filePath: string): string {
  try {
    return fs.readFileSync(filePath, 'utf-8');
  } catch (error) {
    throw new Error(`Failed to read text file ${filePath}: ${error}`);
  }
}

/**
 * 写入文本文件
 */
export function writeTextFile(filePath: string, content: string): void {
  try {
    const dir = path.dirname(filePath);
    if (!fs.existsSync(dir)) {
      fs.mkdirSync(dir, { recursive: true });
    }
    fs.writeFileSync(filePath, content, 'utf-8');
  } catch (error) {
    throw new Error(`Failed to write text file ${filePath}: ${error}`);
  }
}

/**
 * 检查文件是否存在
 */
export function fileExists(filePath: string): boolean {
  return fs.existsSync(filePath);
}

/**
 * 检查目录是否存在
 */
export function dirExists(dirPath: string): boolean {
  return fs.existsSync(dirPath) && fs.statSync(dirPath).isDirectory();
}

/**
 * 创建目录
 */
export function ensureDir(dirPath: string): void {
  if (!fs.existsSync(dirPath)) {
    fs.mkdirSync(dirPath, { recursive: true });
  }
}

/**
 * 加载 YAML 配置文件
 */
export function loadYamlConfig<T>(filePath: string): T {
  try {
    const content = fs.readFileSync(filePath, 'utf-8');
    return yaml.load(content) as T;
  } catch (error) {
    throw new Error(`Failed to load YAML config ${filePath}: ${error}`);
  }
}

/**
 * 加载 .env 环境变量文件
 */
export function loadEnvFile(filePath: string): Record<string, string> {
  const env: Record<string, string> = {};
  if (!fs.existsSync(filePath)) {
    return env;
  }

  const content = fs.readFileSync(filePath, 'utf-8');
  const lines = content.split('\n');

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) {
      continue;
    }
    const eqIndex = trimmed.indexOf('=');
    if (eqIndex > 0) {
      const key = trimmed.substring(0, eqIndex).trim();
      let value = trimmed.substring(eqIndex + 1).trim();
      // 去除引号
      if ((value.startsWith('"') && value.endsWith('"')) ||
          (value.startsWith("'") && value.endsWith("'"))) {
        value = value.slice(1, -1);
      }
      env[key] = value;
    }
  }

  return env;
}

/**
 * 从环境变量或配置文件加载配置
 */
export function loadConfig(
  envFile: string,
  yamlFile: string,
  defaults: Record<string, unknown>
): Record<string, unknown> {
  const config = { ...defaults };

  // 加载环境变量文件
  if (fs.existsSync(envFile)) {
    const envVars = loadEnvFile(envFile);
    for (const [key, value] of Object.entries(envVars)) {
      config[key] = value;
    }
  }

  // 加载 YAML 配置
  if (fs.existsSync(yamlFile)) {
    const yamlConfig = loadYamlConfig(yamlFile) as Record<string, unknown>;
    for (const [key, value] of Object.entries(yamlConfig)) {
      config[key] = value;
    }
  }

  return config;
}

/**
 * 执行 Python 模块
 */
export function runPythonModule(
  moduleName: string,
  args: string[],
  cwd?: string
): { success: boolean; output: string; error: string } {
  try {
    const pythonArgs = ['-m', moduleName, ...args];
    const output = execSync(`python ${pythonArgs.join(' ')}`, {
      cwd: cwd || process.cwd(),
      encoding: 'utf-8',
      stdio: 'pipe',
    });
    return { success: true, output, error: '' };
  } catch (error: unknown) {
    const err = error as { stdout?: string; stderr?: string; message?: string };
    return {
      success: false,
      output: err.stdout || '',
      error: err.stderr || err.message || String(error),
    };
  }
}

/**
 * 获取项目根目录
 */
export function getProjectRoot(): string {
  // 假设从 src/ts 执行
  return path.resolve(__dirname, '../../..');
}

/**
 * 格式化文件大小
 */
export function formatFileSize(bytes: number): string {
  const units = ['B', 'KB', 'MB', 'GB'];
  let size = bytes;
  let unitIndex = 0;
  while (size >= 1024 && unitIndex < units.length - 1) {
    size /= 1024;
    unitIndex++;
  }
  return `${size.toFixed(2)} ${units[unitIndex]}`;
}

/**
 * 格式化路径（转为相对路径显示）
 */
export function formatPath(filePath: string, basePath?: string): string {
  if (!basePath) {
    basePath = process.cwd();
  }
  return path.relative(basePath, filePath);
}
