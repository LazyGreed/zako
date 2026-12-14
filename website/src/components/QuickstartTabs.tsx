'use client';

import { useState } from 'react';
import { Check, Copy } from 'lucide-react';

interface ProfileSpec {
  id: string;
  tabLabel: string;
  arch: string;
  build: string;
  serve: string;
  cli: string;
}

const PROFILES: ProfileSpec[] = [
  {
    id: 'sm86',
    tabLabel: 'RTX 3050 · sm_86',
    arch: 'Ampere 6 GB · Cyber-Q4_K_M + DFlash2',
    build: 'make -C engines/zako core ARCH=sm_86 -j$(nproc)',
    serve: `uv run python engines/zako/tools/serve_zako.py \\
  --track auto --host 127.0.0.1 --port 8080 --lazy-load --idle-timeout 300`,
    cli: `./engines/zako/zako-core \\
  --model models/Cyber-Q4_K_M/cyber_q4km.q4iq \\
  --dflash models/DFlash2/dflash2_q4.q4iq \\
  --kv int8 --max-seq 262144 --max-new 256 --mode hybrid`,
  },
  {
    id: 'sm120a',
    tabLabel: 'RTX 5070 Ti · sm_120a',
    arch: 'Blackwell 16 GB · LAMQ-14.7GB + DFlash2',
    build: 'make -C engines/zako lamq14 ARCH=sm_120a -j12',
    serve: `uv run python engines/zako/tools/serve_zako.py \\
  --track auto --host 127.0.0.1 --port 8080 --lazy-load --idle-timeout 300`,
    cli: `OMP_NUM_THREADS=12 ./engines/zako/zako-lamq14 \\
  --model models/Qwen4-35B-A3B-LAMQ14/lamq14.q4iq \\
  --dflash models/DFlash2/dflash2_m4_coding_v4.q4iq \\
  --vram-target-mib 11000 --max-seq 262144 --max-new 256 --mode hybrid`,
  },
  {
    id: 'sm121a',
    tabLabel: 'DGX Spark · sm_121a',
    arch: 'Grace-Blackwell Unified · Swift-Q4_K_XL + DFlash2',
    build: 'make -C engines/zako core ARCH=sm_121a -j8',
    serve: `uv run python engines/zako/tools/serve_zako.py \\
  --track auto --host 127.0.0.1 --port 8080 --lazy-load --idle-timeout 300`,
    cli: `ZAKO_PROFILE=gb10 OMP_NUM_THREADS=8 ./engines/zako/zako-core \\
  --model models/Swift-Qwen4-35B-A3B-Q4_K_XL/swift_q4kxl.q4iq \\
  --ple-gguf models/Swift-Qwen4-35B-A3B-Q4_K_XL/Swift-Qwen4-35B-A3B-Q4_K_XL-00002-of-00002.gguf \\
  --dflash models/DFlash2/dflash2_q4.q4iq \\
  --kv int8 --max-seq 262144 --max-new 256 --mode hybrid`,
  },
];

function CodePanel({ label, code }: { label: string; code: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard unavailable in insecure context
    }
  };

  return (
    <div className="border border-rules bg-paper">
      <div className="flex items-center justify-between border-b border-rules bg-paper-alt px-4 py-2">
        <span className="font-mono text-xs uppercase tracking-[0.1em] text-graphite">
          {label}
        </span>
        <button
          type="button"
          onClick={handleCopy}
          aria-label={`Copy ${label} command`}
          className="inline-flex items-center gap-1.5 border border-rules bg-paper px-2 py-1 font-mono text-[11px] uppercase tracking-[0.08em] text-ink transition-colors duration-150 hover:border-ink hover:bg-paper-alt"
        >
          {copied ? (
            <>
              <Check className="h-3 w-3 text-cobalt" aria-hidden="true" />
              <span>Copied</span>
            </>
          ) : (
            <>
              <Copy className="h-3 w-3 text-graphite" aria-hidden="true" />
              <span>Copy</span>
            </>
          )}
        </button>
      </div>
      <pre className="scroll-region m-0 p-4 font-mono text-xs leading-relaxed text-ink">
        <code>{code}</code>
      </pre>
    </div>
  );
}

export function QuickstartTabs() {
  const [activeId, setActiveId] = useState<string>('sm120a');
  const active = PROFILES.find((p) => p.id === activeId) ?? PROFILES[1];

  return (
    <div className="space-y-4">
      <div
        role="tablist"
        aria-label="Target GPU profile"
        className="flex flex-wrap border-b border-rules"
      >
        {PROFILES.map((profile) => {
          const isSelected = profile.id === active.id;
          return (
            <button
              key={profile.id}
              type="button"
              role="tab"
              aria-selected={isSelected}
              onClick={() => setActiveId(profile.id)}
              className={`-mb-px border-b-2 px-4 py-3 font-mono text-xs uppercase tracking-[0.08em] transition-colors duration-150 ${
                isSelected
                  ? 'border-cobalt bg-paper-alt font-medium text-ink'
                  : 'border-transparent text-graphite hover:text-ink'
              }`}
            >
              {profile.tabLabel}
            </button>
          );
        })}
      </div>

      <p className="font-mono text-xs uppercase tracking-[0.08em] text-graphite">
        Target: <span className="text-ink">{active.arch}</span> · Always pass{' '}
        <code className="border border-rules bg-paper-alt px-1 py-0.5 text-ink">
          --dflash
        </code>{' '}
        with{' '}
        <code className="border border-rules bg-paper-alt px-1 py-0.5 text-ink">
          --mode hybrid
        </code>
        .
      </p>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <CodePanel label="01 / Build" code={active.build} />
        <CodePanel label="02 / Serve (OpenAI HTTP/SSE)" code={active.serve} />
      </div>
      <CodePanel label="03 / Direct C++ CLI" code={active.cli} />
    </div>
  );
}
