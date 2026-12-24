'use client';

import { useState } from 'react';
import Link from 'next/link';
import { useSearchContext } from 'fumadocs-ui/provider';
import { ArrowUpRight, Menu, Search, X } from 'lucide-react';
import { ThemeToggle } from './ThemeToggle';

const NAV_ITEMS = [
  { label: 'Performance', href: '#performance', external: false },
  { label: 'Architecture', href: '#architecture', external: false },
  { label: 'Serving', href: '#serving', external: false },
  { label: 'Research', href: '/research/inference-under-constraint', external: false },
  { label: 'Docs', href: '/docs', external: false },
  { label: 'GitHub', href: 'https://github.com/LazyGreed/zako', external: true },
] as const;

export function SiteHeader() {
  const { setOpenSearch } = useSearchContext();
  const [menuOpen, setMenuOpen] = useState(false);

  return (
    <header className="sticky top-0 z-40 border-b border-rules bg-paper">
      <div className="editorial-container flex h-16 items-center justify-between gap-4">
        <div className="flex items-center gap-6">
          <Link
            href="/"
            className="inline-flex items-baseline gap-2.5 text-ink no-underline"
          >
            <span className="font-sans text-lg font-bold tracking-[-0.03em]">
              zako
            </span>
            <span className="border border-rules bg-paper-alt px-1.5 py-0.5 font-mono text-[11px] uppercase tracking-[0.12em] text-graphite">
              v0.2.25
            </span>
          </Link>

          <nav aria-label="Primary navigation" className="hidden lg:flex items-center gap-4">
            {NAV_ITEMS.map((item) =>
              item.external || item.href.startsWith('/research/') ? (
                <a
                  key={item.label}
                  href={item.href}
                  target={item.external ? '_blank' : undefined}
                  rel={item.external ? 'noreferrer' : undefined}
                  className="inline-flex items-center gap-1 text-sm font-medium text-graphite transition-colors duration-150 hover:text-ink"
                >
                  <span>{item.label}</span>
                  {item.external && <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />}
                </a>
              ) : (
                <Link
                  key={item.label}
                  href={item.href}
                  className="text-sm font-medium text-graphite transition-colors duration-150 hover:text-ink"
                >
                  {item.label}
                </Link>
              )
            )}
          </nav>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setOpenSearch(true)}
            aria-label="Search documentation"
            className="inline-flex h-9 items-center gap-2 border border-rules bg-paper px-3 font-mono text-xs text-graphite transition-colors duration-150 hover:border-ink hover:bg-paper-alt hover:text-ink"
          >
            <Search className="h-3.5 w-3.5" aria-hidden="true" />
            <span className="hidden sm:inline">Search</span>
            <kbd className="hidden border border-rules bg-paper-alt px-1 py-0.5 text-[10px] text-graphite lg:inline">
              Cmd+K
            </kbd>
          </button>

          <ThemeToggle />

          <button
            type="button"
            onClick={() => setMenuOpen((v) => !v)}
            aria-label={menuOpen ? 'Close navigation menu' : 'Open navigation menu'}
            aria-expanded={menuOpen}
            className="inline-flex h-9 w-9 items-center justify-center border border-rules bg-paper text-ink lg:hidden"
          >
            {menuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>
        </div>
      </div>

      {menuOpen && (
        <nav
          aria-label="Mobile navigation"
          className="border-t border-rules bg-paper lg:hidden"
        >
          <div className="editorial-container flex flex-col divide-y divide-rules py-2">
            {NAV_ITEMS.map((item) =>
              item.external || item.href.startsWith('/research/') ? (
                <a
                  key={item.label}
                  href={item.href}
                  target={item.external ? '_blank' : undefined}
                  rel={item.external ? 'noreferrer' : undefined}
                  onClick={() => setMenuOpen(false)}
                  className="flex items-center justify-between py-3 text-sm font-medium text-ink"
                >
                  <span>{item.label}</span>
                  {item.external && <ArrowUpRight className="h-4 w-4 text-graphite" aria-hidden="true" />}
                </a>
              ) : (
                <Link
                  key={item.label}
                  href={item.href}
                  onClick={() => setMenuOpen(false)}
                  className="py-3 text-sm font-medium text-ink"
                >
                  {item.label}
                </Link>
              )
            )}
          </div>
        </nav>
      )}
    </header>
  );
}
