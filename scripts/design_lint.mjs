#!/usr/bin/env node
/**
 * scripts/design_lint.mjs — Automated Design Guardrails Linter
 *
 * Enforces PART B requirements strictly across frontend source files:
 * 1. No uppercase classes / text-transform (sentence case required).
 * 2. No letter-spacing / tracking-* classes.
 * 3. No font-mono outside FormattedCode.tsx (Id and Hash components) and tokens.ts.
 * 4. No shadow-* outside the slide-over inspection drawer.
 * 5. No gradients (bg-gradient-*) or blurs (backdrop-blur-*).
 * 6. No hardcoded hex colors outside tokens.ts (or css token definitions).
 * 7. Forbidden color names: cyan, emerald, teal, purple, slate-9xx.
 * 8. No animate-pulse outside skeleton loaders.
 * 9. No emoji characters in source files.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');
const FRONTEND_SRC = path.join(REPO_ROOT, 'frontend', 'src');

const FORBIDDEN_COLORS = ['cyan', 'emerald', 'teal', 'purple', 'slate-9'];
const EMOJI_REGEX = /[\u{1F300}-\u{1F9FF}\u{2600}-\u{26FF}\u{2700}-\u{27BF}]/u;

let violationsCount = 0;

function getAllSourceFiles(dir) {
  let results = [];
  const list = fs.readdirSync(dir);
  for (const file of list) {
    const fullPath = path.join(dir, file);
    const stat = fs.statSync(fullPath);
    if (stat && stat.isDirectory()) {
      if (file !== 'node_modules' && file !== 'dist' && file !== '.git') {
        results = results.concat(getAllSourceFiles(fullPath));
      }
    } else if (file.endsWith('.tsx') || file.endsWith('.ts') || file.endsWith('.css')) {
      results.push(fullPath);
    }
  }
  return results;
}

function lintFile(filePath) {
  const relPath = path.relative(REPO_ROOT, filePath).replace(/\\/g, '/');
  const isTokensFile = relPath.endsWith('tokens.ts');
  const isFormattedCodeFile = relPath.endsWith('FormattedCode.tsx');
  const isCssFile = relPath.endsWith('.css');
  const isTestFile = relPath.includes('/tests/');

  const content = fs.readFileSync(filePath, 'utf-8');
  const lines = content.split('\n');

  lines.forEach((line, lineIdx) => {
    const lineNum = lineIdx + 1;
    const trimmed = line.trim();

    // Skip comments
    if (trimmed.startsWith('//') || trimmed.startsWith('/*') || trimmed.startsWith('*')) {
      return;
    }

    // 1. Check uppercase
    if (!isTestFile && /\buppercase\b/.test(line)) {
      console.error(`[FAIL] ${relPath}:${lineNum} - Forbidden class 'uppercase' found. Use sentence case.`);
      violationsCount++;
    }

    // 2. Check tracking-*
    if (/\btracking-(?:tighter|tight|normal|wide|wider|widest)\b/.test(line)) {
      console.error(`[FAIL] ${relPath}:${lineNum} - Forbidden tracking-* class found.`);
      violationsCount++;
    }

    // 3. Check font-mono outside FormattedCode.tsx and tokens.ts
    if (!isTokensFile && !isFormattedCodeFile && /\bfont-mono\b/.test(line)) {
      console.error(`[FAIL] ${relPath}:${lineNum} - 'font-mono' found outside FormattedCode.tsx. Wrap in <Id> or <Hash>.`);
      violationsCount++;
    }

    // 4. Check shadow-* outside drawer
    if (/\bshadow-(?:sm|md|lg|xl|2xl|inner|none|glow\S*)\b/.test(line)) {
      // Allowed only if explicitly drawer or on shadow-drawer
      if (!line.includes('shadow-drawer') && !line.includes('inspection-drawer') && !line.includes('drawerAlert')) {
        console.error(`[FAIL] ${relPath}:${lineNum} - Forbidden shadow class found outside drawer.`);
        violationsCount++;
      }
    }

    // 5. Check gradients / blurs
    if (/\bbg-gradient-\S+\b/.test(line) || /\bbackdrop-blur-\S+\b/.test(line)) {
      console.error(`[FAIL] ${relPath}:${lineNum} - Forbidden gradient or backdrop-blur class found.`);
      violationsCount++;
    }

    // 6. Check forbidden color names
    for (const color of FORBIDDEN_COLORS) {
      const colorRegex = new RegExp(`\\b(?:text|bg|border|ring|fill|from|to|via)-${color}\\b`, 'i');
      if (colorRegex.test(line)) {
        console.error(`[FAIL] ${relPath}:${lineNum} - Forbidden color '${color}' found in className.`);
        violationsCount++;
      }
    }

    // 7. Check inline hex colors outside tokens.ts and CSS root variables
    if (!isTokensFile && !isCssFile && !isTestFile) {
      const hexMatches = line.match(/#[0-9a-fA-F]{3,8}\b/g);
      if (hexMatches) {
        // Exclude URL hashes like #alert-
        const nonUrlHex = hexMatches.filter((h) => !line.includes(`'${h}`) && !line.includes(`"${h}`) && !line.includes(`alert-`));
        if (nonUrlHex.length > 0) {
          console.error(`[FAIL] ${relPath}:${lineNum} - Inline hex colors (${nonUrlHex.join(', ')}) found outside tokens.ts.`);
          violationsCount++;
        }
      }
    }

    // 8. Check animate-pulse outside skeletons
    if (/\banimate-pulse\b/.test(line) && !line.toLowerCase().includes('skeleton')) {
      console.error(`[FAIL] ${relPath}:${lineNum} - 'animate-pulse' found outside skeleton loader.`);
      violationsCount++;
    }

    // 9. Check emoji
    if (EMOJI_REGEX.test(line)) {
      console.error(`[FAIL] ${relPath}:${lineNum} - Emoji character found in source code.`);
      violationsCount++;
    }
  });
}

console.log('=== Running design_lint.mjs on frontend/src ===');
const files = getAllSourceFiles(FRONTEND_SRC);
console.log(`Auditing ${files.length} source files against sober design constraints...`);

for (const file of files) {
  lintFile(file);
}

if (violationsCount === 0) {
  console.log(`\n[PASS] All ${files.length} files passed design lint cleanly! Zero violations found.`);
  process.exit(0);
} else {
  console.error(`\n[FAIL] Found ${violationsCount} design lint violations.`);
  process.exit(1);
}
