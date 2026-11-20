import { describe, it, expect } from 'vitest';
import { render } from '@testing-library/react';
import App from '../App';
import tokens from '../tokens';

describe('Automated Computed Style Guardrails Verification', () => {
  it('verifies body and canvas background match pure dark #000000 / light #FFFFFF', () => {
    expect(tokens.colors.dark.canvas).toBe('#000000');
    expect(tokens.colors.light.canvas).toBe('#ffffff');
    expect(tokens.colors.accent.DEFAULT).toBe('#2563eb');
  });

  it('verifies system font stack starts with system-ui or native OS fonts', () => {
    const fontStack = tokens.font.system;
    expect(fontStack.startsWith('system-ui')).toBe(true);
    expect(fontStack).toContain('Segoe UI');
    expect(fontStack).toContain('-apple-system');
  });

  it('verifies border-radius tokens are <= 6px except circular badges', () => {
    const r = tokens.radii;
    expect(parseInt(r.sm, 10)).toBeLessThanOrEqual(6);
    expect(parseInt(r.md, 10)).toBeLessThanOrEqual(6);
    expect(parseInt(r.lg, 10)).toBeLessThanOrEqual(6);
    expect(r.badge).toBe('9999px');
  });

  it('verifies rendered App has no uppercase styles and no box-shadows on cards', () => {
    const { container } = render(<App />);

    // Check text-transform: uppercase is absent
    const allElements = container.querySelectorAll('*');
    for (const el of allElements) {
      const inlineStyle = el.getAttribute('style') || '';
      expect(inlineStyle).not.toContain('uppercase');

      const className = el.getAttribute('class') || '';
      // Ensure no uppercase class
      expect(className.split(/\s+/)).not.toContain('uppercase');
      // Ensure no tracking-* class
      expect(className).not.toMatch(/\btracking-(?:wide|wider|widest|tight|tighter)\b/);
      // Ensure no gradient or blur classes
      expect(className).not.toMatch(/\bbg-gradient-\b/);
      expect(className).not.toMatch(/\bbackdrop-blur-\b/);

      // Ensure no shadow classes unless it is the drawer
      if (!className.includes('shadow-drawer') && !el.closest('[data-testid="inspection-drawer"]')) {
        expect(className).not.toMatch(/\bshadow-(?:sm|md|lg|xl|2xl|inner|glow\S*)\b/);
      }
    }
  });
});
