import Link from 'next/link';
import { ArrowRight, ArrowUpRight } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { PerformanceChart } from '@/components/PerformanceChart';
import { ArchitectureDiagram } from '@/components/ArchitectureDiagram';
import { QuickstartTabs } from '@/components/QuickstartTabs';

const TELEMETRY_RAIL = [
  {
    value: '4,248 tok/s',
    label: 'DGX Spark GB10 (sm_121a)',
    detail: '2K warm prefill (NOSPEC) · Swift-Q5_K_M',
  },
  {
    value: '337 tok/s',
    label: 'RTX 5070 Ti (sm_120a)',
    detail: 'Selected HYBRID decode peak (153–337 T=0)',
  },
  {
    value: '40.5 tok/s',
    label: 'RTX 3050 6 GB (sm_86)',
    detail: 'Cyber-Q4_K_M · DFLASH · 4.60 GiB ledger',
  },
  {
    value: '256K · 0-DIFF',
    label: 'Verified Context & Parity',
    detail: '262,144 total context · up to 32K output',
  },
];

const BENCHMARK_ROWS = [
  {
    hardware: 'RTX 3050 6 GB',
    target: 'sm_86',
    model: 'Cyber-Q4_K_M + DFlash2',
    prefill: '228 tok/s (24K)',
    decodeT0: '40.5 DFLASH / 40.0 HYBRID tok/s',
    decodeTgt0: '46.0 tok/s',
    memory: '4.60 GiB ledger / 5,050 MiB cap',
    parity: '128/128 0-DIFF',
  },
  {
    hardware: 'RTX 5070 Ti 16 GB',
    target: 'sm_120a',
    model: 'LAMQ-14.7GB + DFlash2',
    prefill: '3,085 tok/s (16K, NOSPEC)',
    decodeT0: '153–337 tok/s',
    decodeTgt0: '82–235 tok/s',
    memory: '11,082 / 11,412 MiB',
    parity: '0-DIFF · 0 spills',
  },
  {
    hardware: 'DGX Spark GB10',
    target: 'sm_121a',
    model: 'Swift-Q4_K_XL + DFlash2',
    prefill: '4,248 tok/s (2K warm, NOSPEC)',
    decodeT0: '98–160 tok/s',
    decodeTgt0: '76–106 tok/s',
    memory: '29,873 / 30,720 MiB unified',
    parity: '128/128 0-DIFF',
  },
];

const ARCH_NOTES = [
  {
    index: 'A1',
    title: 'Hard memory contracts',
    body: 'HardwareProfile and AllocationLedger enforce strict VRAM, host RAM, and CPU thread ceilings at startup and runtime — zero silent OOM or oversubscription.',
  },
  {
    index: 'A2',
    title: '3-tier & unified MoE residency',
    body: 'Experts tier dynamically across VRAM, zero-copy UVA pinned RAM, and NVMe on discrete GPUs; DGX Spark GB10 keeps all 10,240/10,240 experts resident under 30 GiB.',
  },
  {
    index: 'A3',
    title: 'Zero-page-cache io_uring PLE',
    body: 'O_DIRECT + Linux io_uring (QD=32 on GB10) streams 14+ GiB PLE tables with 37.3x faster cold reads and zero OS page-cache pressure.',
  },
  {
    index: 'A4',
    title: 'Exact hybrid speculative decode',
    body: 'Combines DFlash2 drafting and prompt lookup with 0-DIFF greedy parity (T=0) and distribution-exact Leviathan rejection sampling (T>0).',
  },
  {
    index: 'A5',
    title: 'Fused GPU Top-32 T>0 verify',
    body: '1-pass INT8-TC (zako-core) and L2-hot BF16-TC (zako-lamq14) Top-32 LM-head inside verify CUDA graphs: 1 KB zero-copy pinned output vs 8 MB D2H, 0 MiB extra VRAM.',
  },
  {
    index: 'A6',
    title: 'Zero-stall SSE & prefix cache',
    body: 'Bounded <= 512 MiB host-RAM multi-session prefix cache (409.5K tok/s cached 64K prefill), incremental <tool_call> SSE streaming with keepalives, and cooperative CANCEL.',
  },
];

const SAMPLING_ROWS = [
  {
    mode: 'Thinking ON (default)',
    temp: '1.0',
    topP: '0.95',
    topK: '20',
    minP: '0.0',
    notes: 'reasoning_effort: xhigh / high / low',
  },
  {
    mode: 'Thinking OFF',
    temp: '0.7',
    topP: '0.80',
    topK: '20',
    minP: '0.0',
    notes: 'presence_penalty=1.5 (temp=0 -> 0-DIFF greedy)',
  },
  {
    mode: 'Phase-Split (think_temperature)',
    temp: '1.0 -> 0.7',
    topP: '0.95',
    topK: '20',
    minP: '0.0',
    notes: 'Switches temperature on </think> (248069)',
  },
];

const DOC_ARCHIVE = [
  {
    num: '00',
    title: 'Research Note 001 — Inference Under Constraint',
    slug: '/docs/research-note',
    meta: 'Research synthesis, evidence boundaries, interactive figures, and proposed experiments',
  },
  {
    num: '01',
    title: 'System Architecture',
    slug: '/docs/architecture',
    meta: 'Hardware contracts, memory tiers, io_uring PLE, QSA-Top2048, hybrid spec decode',
  },
  {
    num: '02',
    title: 'Ampere sm_86 Research (RTX 3050 6 GB)',
    slug: '/docs/ampere-sm86',
    meta: 'Roofline analysis, 128/128 0-DIFF parity, DFlash2 in 4.60 GiB VRAM, 24K NIAH',
  },
  {
    num: '03',
    title: 'Blackwell sm_120a Research (RTX 5070 Ti 16 GB)',
    slug: '/docs/blackwell-sm120',
    meta: 'Waves 5–18, spill-free Grouped-GEMM MoE prefill, streaming BF16-TC DFlash2',
  },
  {
    num: '04',
    title: 'DGX Spark GB10 sm_121a Research',
    slug: '/docs/gb10-sm121a-dgx',
    meta: 'Rounds 1–7, 4,248 tok/s 2K prefill, 10,240/10,240 VRAM experts, 64K/128K NIAH',
  },
  {
    num: '05',
    title: 'Cross-GPU Benchmarks',
    slug: '/docs/benchmarks',
    meta: 'Full throughput tables, 256K harness, SHA-256 release certs, repro commands',
  },
  {
    num: '06',
    title: 'Models & .q4iq Formats',
    slug: '/docs/models-and-formats',
    meta: 'Native .q4iq binary layout, packing scripts, model registry, drafter pairing',
  },
  {
    num: '07',
    title: 'Serving & OpenAI Clients',
    slug: '/docs/serving-and-clients',
    meta: 'serve_zako.py HTTP/SSE API, cached_tokens, cooperative CANCEL, systemd unit',
  },
  {
    num: '08',
    title: 'LAMQ14 P0 / P1 / P2 Baseline Report',
    slug: '/docs/lamq14-report',
    meta: 'Historical P0/P1/P2 baseline measurements and prefix-cache validation report',
  },
];

export default function HomePage() {
  return (
    <div className="min-h-screen bg-paper text-ink">
      <SiteHeader />

      <main>
        {/* 01 / Asymmetric 8/4 Hero */}
        <section className="border-b border-rules py-16 md:py-24">
          <div className="editorial-container">
            <div className="mb-8 flex items-center justify-between border-b border-rules pb-4">
              <span className="index-label">01 / NATIVE CUDA INFERENCE ENGINE</span>
              <span className="hidden font-mono text-xs uppercase tracking-[0.1em] text-graphite sm:inline">
                C++17 · CUDA · ZERO PYTORCH · ZERO LLAMA.CPP
              </span>
            </div>

            <div className="grid grid-cols-1 gap-12 lg:grid-cols-12 lg:gap-10">
              <div className="min-w-0 lg:col-span-8">
                <h1 className="display-title text-ink">
                  Qwen4-35B-A3B,{' '}
                  <span className="display-emphasis">engineered</span> for 256K.
                </h1>

                <p className="mt-7 max-w-[62ch] text-[17px] leading-[1.65] text-ink/90">
                  <code className="font-mono text-[15px] font-medium">zako</code>{' '}
                  executes Qwen4-35B-A3B directly in native C++17 and CUDA across
                  Ampere (<code className="font-mono text-[15px]">sm_86</code>),
                  Blackwell (<code className="font-mono text-[15px]">sm_120a</code>),
                  and Grace-Blackwell (
                  <code className="font-mono text-[15px]">sm_121a</code>). Every
                  profile enforces hard VRAM, host RAM, and thread contracts with
                  exact <code className="font-mono text-[15px]">0-DIFF</code>{' '}
                  greedy parity and distribution-exact{' '}
                  <code className="font-mono text-[15px]">T &gt; 0</code>{' '}
                  speculative decoding.
                </p>

                <div className="mt-8 flex flex-wrap items-center gap-3">
                  <Link
                    href="/docs"
                    className="inline-flex h-11 items-center gap-2 border border-ink bg-ink px-5 text-sm font-semibold text-paper transition-colors duration-150 hover:border-cobalt hover:bg-cobalt hover:text-paper"
                  >
                    <span>Read documentation</span>
                    <ArrowRight className="h-4 w-4" aria-hidden="true" />
                  </Link>
                  <a
                    href="#serving"
                    className="inline-flex h-11 items-center gap-2 border border-ink bg-paper px-5 text-sm font-semibold text-ink transition-colors duration-150 hover:bg-paper-alt"
                  >
                    <span>Quickstart</span>
                  </a>
                  <a href="/research/inference-under-constraint" className="inline-flex h-11 items-center gap-2 border border-rules px-5 text-sm font-semibold text-ink transition-colors hover:border-cobalt hover:text-cobalt-deep">
                    Read research note <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
                  </a>
                </div>
              </div>

              {/* Right 4-col ruled telemetry rail */}
              <aside
                aria-label="Verified hardware telemetry"
                className="min-w-0 border-t border-rules pt-6 lg:col-span-4 lg:border-t-0 lg:border-l lg:pt-0 lg:pl-8"
              >
                <div className="mb-4 font-mono text-xs uppercase tracking-[0.12em] text-graphite">
                  VERIFIED TELEMETRY · v0.1.0
                </div>
                <dl className="divide-y divide-rules border-y border-rules">
                  {TELEMETRY_RAIL.map((item) => (
                    <div
                      key={item.label}
                      className="border-l-2 border-cobalt py-3.5 pl-4"
                    >
                      <dt className="font-mono text-xs uppercase tracking-[0.08em] text-graphite">
                        {item.label}
                      </dt>
                      <dd className="tabular-nums mt-1 font-sans text-2xl font-bold tracking-tight text-ink">
                        {item.value}
                      </dd>
                      <dd className="mt-0.5 font-mono text-xs text-graphite">
                        {item.detail}
                      </dd>
                    </div>
                  ))}
                </dl>
              </aside>
            </div>
          </div>
        </section>

        {/* Featured research / Living Notebook */}
        <section id="research" className="border-b border-rules py-12 md:py-16" aria-labelledby="research-title">
          <div className="editorial-container grid grid-cols-1 gap-8 lg:grid-cols-12 lg:gap-10">
            <div className="lg:col-span-8">
              <div className="index-label">LIVING NOTEBOOK / RESEARCH NOTE 001 / 14 DEC 2026</div>
              <h2 id="research-title" className="mt-4 font-sans text-4xl font-semibold tracking-[-0.055em] text-ink md:text-6xl">
                Inference under <span className="display-emphasis">constraint.</span>
              </h2>
              <p className="mt-4 max-w-[66ch] text-base leading-relaxed text-graphite">
                What happens when a language model stops being a collection of tensors that must fit in memory,
                and becomes a computation whose data moves on demand? Explore the mechanisms, benchmark evidence,
                and unanswered questions behind Zako.
              </p>
              <a href="/research/inference-under-constraint" className="mt-6 inline-flex items-center gap-2 font-mono text-xs uppercase tracking-[0.08em] text-cobalt-deep underline underline-offset-4 hover:text-cobalt">
                Read the interactive research note <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
              </a>
            </div>
            <aside className="border-t border-rules pt-4 lg:col-span-4 lg:border-t-0 lg:border-l lg:pt-0 lg:pl-8">
              <div className="index-label">8 PRACTICAL WORKLOADS / GREEDY DECODE</div>
              <div className="mt-4 divide-y divide-rules border-y border-rules">
                <div className="py-3"><div className="font-mono text-xs text-graphite">RTX 3050 · 24.46 → 39.17 tok/s</div><div className="mt-1 text-3xl font-semibold tracking-tight text-ink">1.60×</div></div>
                <div className="py-3"><div className="font-mono text-xs text-graphite">RTX 5070 Ti · 79.20 → 108.96 tok/s</div><div className="mt-1 text-3xl font-semibold tracking-tight text-ink">1.38×</div></div>
              </div>
              <p className="mt-3 text-xs leading-relaxed text-graphite">NOSPEC vs HYBRID arithmetic means, repository-reported. Different model packs; not a controlled cross-GPU comparison.</p>
            </aside>
          </div>
        </section>

        {/* 02 / Measured Performance */}
        <section id="performance" className="border-b border-rules py-16 md:py-24">
          <div className="editorial-container space-y-10">
            <div className="flex flex-wrap items-end justify-between gap-4 border-b border-rules pb-4">
              <div>
                <div className="index-label">02 / MEASURED PERFORMANCE</div>
                <h2 className="editorial-headline mt-2 font-sans text-3xl font-bold tracking-[-0.03em] text-ink md:text-4xl">
                  Cross-GPU throughput under strict memory ceilings
                </h2>
              </div>
              <Link
                href="/docs/benchmarks"
                className="inline-flex items-center gap-1 font-mono text-xs uppercase tracking-[0.1em] text-cobalt-deep underline underline-offset-4 hover:text-cobalt"
              >
                <span>Full benchmark tables</span>
                <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
              </Link>
            </div>

            <div className="scroll-region border border-rules">
              <table className="w-full min-w-[760px] border-collapse text-left text-sm">
                <thead>
                  <tr className="border-b border-rules bg-paper-alt font-mono text-xs uppercase tracking-[0.08em] text-graphite">
                    <th className="px-4 py-3 font-medium">Hardware</th>
                    <th className="px-4 py-3 font-medium">Target</th>
                    <th className="px-4 py-3 font-medium">Model</th>
                    <th className="px-4 py-3 text-right font-medium">Prefill</th>
                    <th className="px-4 py-3 text-right font-medium">Decode (T=0)</th>
                    <th className="px-4 py-3 text-right font-medium">Decode (T&gt;0)</th>
                    <th className="px-4 py-3 text-right font-medium">Peak Memory</th>
                    <th className="px-4 py-3 font-medium">Parity</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-rules bg-paper">
                  {BENCHMARK_ROWS.map((row) => (
                    <tr
                      key={row.hardware}
                      className="transition-colors duration-150 hover:bg-paper-alt/60"
                    >
                      <td className="px-4 py-3.5 font-semibold text-ink">
                        {row.hardware}
                      </td>
                      <td className="px-4 py-3.5 font-mono text-xs text-graphite">
                        {row.target}
                      </td>
                      <td className="px-4 py-3.5 font-mono text-xs text-ink">
                        {row.model}
                      </td>
                      <td className="tabular-nums px-4 py-3.5 text-right font-mono text-xs font-medium text-ink">
                        {row.prefill}
                      </td>
                      <td className="tabular-nums px-4 py-3.5 text-right font-mono text-xs font-semibold text-cobalt-deep">
                        {row.decodeT0}
                      </td>
                      <td className="tabular-nums px-4 py-3.5 text-right font-mono text-xs text-ink">
                        {row.decodeTgt0}
                      </td>
                      <td className="tabular-nums px-4 py-3.5 text-right font-mono text-xs text-graphite">
                        {row.memory}
                      </td>
                      <td className="px-4 py-3.5 font-mono text-xs text-ink">
                        {row.parity}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <p className="text-sm leading-relaxed text-graphite">Selected measurements use different prompts, quantizations, cache conditions and decoding modes; prefill rates are not a controlled hardware ranking. See the <a href="/research/inference-under-constraint#benchmarks" className="text-cobalt-deep underline underline-offset-4">practical-workload analysis</a> for same-profile NOSPEC versus HYBRID comparisons.</p>
            <PerformanceChart />
          </div>
        </section>

        {/* 03 / System Architecture */}
        <section id="architecture" className="border-b border-rules py-16 md:py-24">
          <div className="editorial-container space-y-10">
            <div className="flex flex-wrap items-end justify-between gap-4 border-b border-rules pb-4">
              <div>
                <div className="index-label">03 / SYSTEM ARCHITECTURE</div>
                <h2 className="editorial-headline mt-2 font-sans text-3xl font-bold tracking-[-0.03em] text-ink md:text-4xl">
                  Tiered MoE execution and spill-free Blackwell kernels
                </h2>
              </div>
              <div className="flex flex-wrap items-center gap-5">
                <Link
                  href="/docs/architecture"
                  className="inline-flex items-center gap-1 font-mono text-xs uppercase tracking-[0.1em] text-cobalt-deep underline underline-offset-4 hover:text-cobalt"
                >
                  <span>Architecture spec</span>
                  <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                </Link>
                <Link
                  href="/docs/techniques"
                  className="inline-flex items-center gap-1 font-mono text-xs uppercase tracking-[0.1em] text-cobalt-deep underline underline-offset-4 hover:text-cobalt"
                >
                  <span>Techniques catalog</span>
                  <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                </Link>
              </div>
            </div>

            <ArchitectureDiagram />

            <div className="grid grid-cols-1 gap-6 md:grid-cols-2 lg:grid-cols-3">
              {ARCH_NOTES.map((note) => (
                <div
                  key={note.index}
                  className="border-t border-ink pt-4"
                >
                  <div className="font-mono text-xs uppercase tracking-[0.1em] text-cobalt-deep">
                    {note.index}
                  </div>
                  <h3 className="mt-2 font-sans text-lg font-semibold tracking-tight text-ink">
                    {note.title}
                  </h3>
                  <p className="mt-2 text-sm leading-relaxed text-graphite">
                    {note.body}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* 04 / Quickstart & Serving */}
        <section id="serving" className="border-b border-rules py-16 md:py-24">
          <div className="editorial-container space-y-10">
            <div className="flex flex-wrap items-end justify-between gap-4 border-b border-rules pb-4">
              <div>
                <div className="index-label">04 / QUICKSTART &amp; SERVING</div>
                <h2 className="editorial-headline mt-2 font-sans text-3xl font-bold tracking-[-0.03em] text-ink md:text-4xl">
                  Build, serve over OpenAI HTTP/SSE, or run the C++ CLI
                </h2>
              </div>
              <Link
                href="/docs/serving-and-clients"
                className="inline-flex items-center gap-1 font-mono text-xs uppercase tracking-[0.1em] text-cobalt-deep underline underline-offset-4 hover:text-cobalt"
              >
                <span>Serving reference</span>
                <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
              </Link>
            </div>

            <QuickstartTabs />

            <div className="grid grid-cols-1 gap-8 pt-4 lg:grid-cols-12">
              <div className="min-w-0 lg:col-span-7">
                <div className="mb-3 font-mono text-xs uppercase tracking-[0.1em] text-graphite">
                  QWEN4 SAMPLING PRESETS (--sampling-preset qwen4)
                </div>
                <div className="scroll-region border border-rules">
                  <table className="w-full min-w-[520px] border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-rules bg-paper-alt font-mono uppercase tracking-[0.06em] text-graphite">
                        <th className="px-3.5 py-2.5 font-medium">Mode</th>
                        <th className="px-3.5 py-2.5 text-right font-medium">Temp</th>
                        <th className="px-3.5 py-2.5 text-right font-medium">top_p</th>
                        <th className="px-3.5 py-2.5 text-right font-medium">top_k</th>
                        <th className="px-3.5 py-2.5 text-right font-medium">min_p</th>
                        <th className="px-3.5 py-2.5 font-medium">Notes</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-rules bg-paper font-mono">
                      {SAMPLING_ROWS.map((row) => (
                        <tr key={row.mode}>
                          <td className="px-3.5 py-3 font-sans text-xs font-semibold text-ink">
                            {row.mode}
                          </td>
                          <td className="tabular-nums px-3.5 py-3 text-right text-ink">
                            {row.temp}
                          </td>
                          <td className="tabular-nums px-3.5 py-3 text-right text-ink">
                            {row.topP}
                          </td>
                          <td className="tabular-nums px-3.5 py-3 text-right text-ink">
                            {row.topK}
                          </td>
                          <td className="tabular-nums px-3.5 py-3 text-right text-ink">
                            {row.minP}
                          </td>
                          <td className="px-3.5 py-3 text-graphite">{row.notes}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="min-w-0 border-l-2 border-cobalt bg-paper-alt p-5 lg:col-span-5">
                <div className="font-mono text-xs uppercase tracking-[0.1em] text-cobalt-deep">
                  SERVING RUNTIME GUARANTEES
                </div>
                <ul className="mt-4 space-y-3.5 text-sm leading-relaxed text-ink">
                  <li>
                    <strong className="font-semibold">Prefix-cache telemetry:</strong>{' '}
                    Populates{' '}
                    <code className="font-mono text-xs">
                      usage.prompt_tokens_details.cached_tokens
                    </code>{' '}
                    via multi-session{' '}
                    <code className="font-mono text-xs">PrefixCacheTracker</code>{' '}
                    LRU exposed in <code className="font-mono text-xs">/health</code>.
                  </li>
                  <li>
                    <strong className="font-semibold">
                      Incremental tool_calls SSE + keepalives:
                    </strong>{' '}
                    Streams structured{' '}
                    <code className="font-mono text-xs">tool_calls</code> deltas
                    incrementally with periodic SSE keepalive comments so long
                    reasoning phases never time out upstream proxies.
                  </li>
                  <li>
                    <strong className="font-semibold">
                      Cooperative CANCEL &amp; systemd:
                    </strong>{' '}
                    Client disconnects abort active generation over stdin with KV
                    preserved (<code className="font-mono text-xs">engine_restarts=0</code>
                    ); ships with a parameterized user unit at{' '}
                    <code className="font-mono text-xs">
                      deploy/zako-serve.service
                    </code>
                    .
                  </li>
                </ul>
              </div>
            </div>
          </div>
        </section>

        {/* 05 / Documentation Archive */}
        <section className="py-16 md:py-24">
          <div className="editorial-container">
            <div className="mb-8 flex flex-wrap items-end justify-between gap-4 border-b border-rules pb-4">
              <div>
                <div className="index-label">05 / DOCUMENTATION ARCHIVE</div>
                <h2 className="editorial-headline mt-2 font-sans text-3xl font-bold tracking-[-0.03em] text-ink md:text-4xl">
                  Research notes, hardware profiles, and specifications
                </h2>
              </div>
              <Link
                href="/docs"
                className="inline-flex items-center gap-1 font-mono text-xs uppercase tracking-[0.1em] text-cobalt-deep underline underline-offset-4 hover:text-cobalt"
              >
                <span>Open full archive</span>
                <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
              </Link>
            </div>

            <ol className="divide-y divide-rules border-b border-rules">
              {DOC_ARCHIVE.map((doc) => (
                <li key={doc.slug}>
                  <Link
                    href={doc.slug}
                    className="group flex flex-col gap-2 py-5 transition-colors duration-150 hover:bg-paper-alt/60 sm:flex-row sm:items-center sm:justify-between sm:px-3"
                  >
                    <div className="flex items-baseline gap-4 sm:gap-6">
                      <span className="tabular-nums font-mono text-xs uppercase tracking-[0.12em] text-graphite group-hover:text-cobalt">
                        {doc.num}
                      </span>
                      <div>
                        <div className="font-sans text-lg font-semibold tracking-tight text-ink group-hover:text-cobalt-deep">
                          {doc.title}
                        </div>
                        <div className="mt-0.5 text-sm text-graphite">
                          {doc.meta}
                        </div>
                      </div>
                    </div>
                    <ArrowUpRight
                      className="h-4 w-4 shrink-0 text-graphite transition-transform duration-150 group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-cobalt"
                      aria-hidden="true"
                    />
                  </Link>
                </li>
              ))}
            </ol>
          </div>
        </section>
      </main>

      {/* Colophon Footer */}
      <footer className="border-t border-rules bg-paper-alt py-10">
        <div className="editorial-container flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-xs uppercase tracking-[0.08em] text-graphite">
            <span className="font-medium text-ink">zako v0.1.0</span>
            <span>·</span>
            <span>zako.kosal.dev</span>
            <span>·</span>
            <span>GPLv3 + CUDA Exception</span>
          </div>
          <div className="flex items-center gap-5 font-mono text-xs uppercase tracking-[0.08em]">
            <Link
              href="/docs"
              className="text-ink underline underline-offset-4 hover:text-cobalt"
            >
              Docs
            </Link>
            <a href="/research/inference-under-constraint" className="text-ink underline underline-offset-4 hover:text-cobalt">Research</a>
            <a
              href="https://github.com/LazyGreed/zako"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-ink underline underline-offset-4 hover:text-cobalt"
            >
              <span>GitHub</span>
              <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}
