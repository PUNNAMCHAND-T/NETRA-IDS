import React from 'react';

interface EscapedTextProps {
  content: string;
  className?: string;
  as?: 'p' | 'span' | 'div' | 'pre';
}

/**
 * EscapedText component
 *
 * Prevents XSS by rendering untrusted text through React's text node
 * escaping mechanism (never using dangerouslySetInnerHTML, innerHTML, or unescaped HTML parsers).
 */
export const EscapedText: React.FC<EscapedTextProps> = ({
  content,
  className = '',
  as = 'div',
}) => {
  const Component = as;

  // React natively renders children strings as text nodes, escaping any HTML tags (<script>, <img>, etc.)
  // We explicitly ensure content is cast to string and not interpreted as HTML.
  return (
    <Component className={className} data-testid="escaped-text-node">
      {String(content ?? '')}
    </Component>
  );
};
