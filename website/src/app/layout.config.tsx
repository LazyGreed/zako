import type { BaseLayoutProps } from 'fumadocs-ui/layouts/shared';

export const baseOptions: BaseLayoutProps = {
  nav: {
    title: (
      <span className="inline-flex items-baseline gap-2.5">
        <span className="font-sans text-base font-bold tracking-tight text-ink">zako</span>
        <span className="font-mono text-xs uppercase tracking-[0.12em] text-graphite">
          v0.2.19
        </span>
      </span>
    ),
    url: '/',
  },
  githubUrl: 'https://github.com/LazyGreed/zako',
  themeSwitch: {
    mode: 'light-dark-system',
  },
};
