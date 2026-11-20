#!/usr/bin/env node
/**
 * Generate build info with cryptographic numbers hash and git commit state.
 * Node.js script executed during frontend prebuild and predev.
 */

import fs from 'fs';
import path from 'path';
import crypto from 'crypto';
import { execSync } from 'child_process';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');
const FRONTEND_SRC = path.join(ROOT_DIR, 'frontend', 'src');
const BUILD_INFO_FILE = path.join(FRONTEND_SRC, 'buildInfo.json');

const NUMBERS_FILES = [
  path.join(FRONTEND_SRC, 'api', 'benchmarksData.json'),
  path.join(FRONTEND_SRC, 'api', 'limitsData.json'),
  path.join(FRONTEND_SRC, 'api', 'globalImportance.json'),
  path.join(FRONTEND_SRC, 'data', 'curated_examples.json'),
];

export function computeNumbersHash(files) {
  const hasher = crypto.createHash('sha256');
  const sortedFiles = [...files].sort();
  for (const f of sortedFiles) {
    if (fs.existsSync(f)) {
      const content = fs.readFileSync(f);
      // Normalize line endings to LF before hashing
      const normalized = Buffer.from(content.toString('utf-8').replace(/\r\n/g, '\n'), 'utf-8');
      hasher.update(path.basename(f) + ':');
      hasher.update(normalized);
    }
  }
  return hasher.digest('hex').substring(0, 12);
}

export function getGitCommit() {
  try {
    let commit = execSync('git rev-parse --short HEAD', { cwd: ROOT_DIR, encoding: 'utf-8' }).trim();
    const status = execSync('git status --porcelain', { cwd: ROOT_DIR, encoding: 'utf-8' }).trim();
    const statusLines = status.split('\n').filter(l => l.trim() && !l.includes('buildInfo.json'));
    if (statusLines.length > 0) {
      commit += '-dirty';
    }
    return commit;
  } catch {
    return 'unknown';
  }
}

export function generateBuildInfo() {
  const numbersSha256 = computeNumbersHash(NUMBERS_FILES);
  const gitCommit = getGitCommit();
  const buildTime = new Date().toISOString().replace('T', ' ').substring(0, 16) + ' UTC';

  const info = {
    numbersSha256,
    gitCommit,
    buildTime,
  };

  fs.writeFileSync(BUILD_INFO_FILE, JSON.stringify(info, null, 2) + '\n', 'utf-8');
  console.log(`[build_info] Numbers SHA-256: ${numbersSha256} | Commit: ${gitCommit} | Time: ${buildTime}`);
  return info;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  generateBuildInfo();
}
