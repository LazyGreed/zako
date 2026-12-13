import type { ReactNode } from 'react';

interface TechnicalFigureProps {
  idLabel: string;
  title: string;
  caption: string;
  grid?: boolean;
  children: ReactNode;
}

export function TechnicalFigure({
  idLabel,
  title,
  caption,
  grid = true,
  children,
}: TechnicalFigureProps) {
  return (
    <figure className="technical-figure">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-rules bg-paper-alt px-4 py-2.5 sm:px-6">
        <span className="index-label text-ink">{idLabel}</span>
        <span className="font-mono text-xs uppercase tracking-[0.08em] text-graphite">
          {title}
        </span>
      </div>
      <div
        className={`scroll-region p-4 sm:p-6 ${grid ? 'diagram-grid' : 'bg-paper'}`}
      >
        {children}
      </div>
      <figcaption className="border-t border-rules bg-paper-alt px-4 py-3 font-mono text-xs leading-relaxed text-graphite sm:px-6">
        {caption}
      </figcaption>
    </figure>
  );
}
