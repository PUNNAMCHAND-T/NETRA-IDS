import React from 'react';

interface FormattedProps {
  children: React.ReactNode;
  className?: string;
  title?: string;
}

/**
 * Encapsulated monospace identifier adhering to PART B:
 * Monospace is strictly reserved for machine IDs and hashes.
 */
export const Id: React.FC<FormattedProps> = ({ children, className = '', title }) => (
  <span
    className={`font-mono text-[12px] text-zinc-300 ${className}`}
    title={title}
  >
    {children}
  </span>
);

/**
 * Encapsulated monospace cryptographic digest adhering to PART B.
 */
export const Hash: React.FC<FormattedProps> = ({ children, className = '', title }) => (
  <code
    className={`font-mono text-[11px] text-zinc-400 ${className}`}
    title={title}
  >
    {children}
  </code>
);
