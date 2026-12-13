'use client';

import { useEffect, useState } from 'react';
import { useTheme } from 'next-themes';
import { Monitor, Moon, Sun } from 'lucide-react';

const MODES = [
  { id: 'system', label: 'System', Icon: Monitor },
  { id: 'light', label: 'Light', Icon: Sun },
  { id: 'dark', label: 'Dark', Icon: Moon },
] as const;

export function ThemeToggle() {
  const { theme, setTheme } = useTheme();
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    setMounted(true);
  }, []);

  const current = mounted ? (theme ?? 'system') : 'system';
  const nextIndex = (MODES.findIndex((m) => m.id === current) + 1) % MODES.length;
  const activeMode = MODES.find((m) => m.id === current) ?? MODES[0];
  const ActiveIcon = activeMode.Icon;

  return (
    <button
      type="button"
      onClick={() => setTheme(MODES[nextIndex].id)}
      aria-label={`Color theme: ${activeMode.label}. Switch to ${MODES[nextIndex].label}.`}
      title={`Theme: ${activeMode.label} (click for ${MODES[nextIndex].label})`}
      className="inline-flex h-9 items-center gap-1.5 border border-rules bg-paper px-2.5 font-mono text-xs uppercase tracking-[0.08em] text-ink transition-colors duration-150 hover:border-ink hover:bg-paper-alt"
    >
      <ActiveIcon className="h-3.5 w-3.5 text-cobalt" aria-hidden="true" />
      <span className="hidden sm:inline">{mounted ? activeMode.label : 'System'}</span>
    </button>
  );
}
