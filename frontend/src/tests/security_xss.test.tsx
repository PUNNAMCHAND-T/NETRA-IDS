import { describe, it, expect } from 'vitest';
import { render, screen } from '@testing-library/react';
import { EscapedText } from '../components/EscapedText';

describe('SECURITY.md §8 Item 8: Frontend XSS Prevention', () => {
  it('renders <script> tags as literal plain text without DOM execution', () => {
    const maliciousPayload = '<script>window.__xss_flag = true;</script>';
    const { container } = render(<EscapedText content={maliciousPayload} />);

    // Must NOT create a script element in the DOM
    const scriptElements = container.getElementsByTagName('script');
    expect(scriptElements.length).toBe(0);

    // The text content must literally contain the characters '<script>...'
    const element = screen.getByTestId('escaped-text-node');
    expect(element.textContent).toBe(maliciousPayload);
  });

  it('renders dangerous img/onerror attributes as literal plain text', () => {
    const attackPayload = '<img src="invalid.jpg" onerror="alert(\'pwned\')" />';
    const { container } = render(<EscapedText content={attackPayload} />);

    // Must NOT create an img tag
    const imgElements = container.getElementsByTagName('img');
    expect(imgElements.length).toBe(0);

    // Literal string match
    expect(container.textContent).toContain(attackPayload);
  });

  it('handles null, undefined, and non-string inputs safely without crashing', () => {
    // @ts-expect-error testing runtime resistance
    const { container: c1 } = render(<EscapedText content={null} />);
    expect(c1.textContent).toBe('');

    // @ts-expect-error testing runtime resistance
    const { container: c2 } = render(<EscapedText content={undefined} />);
    expect(c2.textContent).toBe('');
  });
});
