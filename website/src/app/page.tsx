import Link from 'next/link';
import project from '../../content/project.json';
import { SiteHeader } from '@/components/SiteHeader';

const endpoint = 'http://127.0.0.1:' + project.port;

function Code({ children }: { children: string }) {
  return <pre className="my-4 overflow-x-auto border border-rules bg-paper-alt p-4 font-mono text-sm leading-relaxed"><code>{children}</code></pre>;
}

function SectionTitle({ index, title }: { index: string; title: string }) {
  return (
    <div className="mb-8">
      <p className="index-label">{index}</p>
      <h2 className="mt-2 text-3xl font-bold tracking-tight md:text-4xl">{title}</h2>
    </div>
  );
}

export default function HomePage() {
  return (
    <div className="min-h-screen bg-paper text-ink">
      <SiteHeader />
      <main>
        <section className="border-b border-rules py-16 md:py-24">
          <div className="editorial-container">
            <div className="flex items-center justify-between border-b border-rules pb-4">
              <span className="index-label">01 / Native CUDA inference</span>
              <span className="font-mono text-xs text-graphite">v{project.version} · {project.benchmark_config.context} ctx · {project.benchmark_config.max_tokens} max tokens</span>
            </div>
            <div className="grid gap-10 pt-10 md:grid-cols-12 md:items-end">
              <div className="md:col-span-8">
                <h1 className="text-6xl font-bold leading-[0.95] tracking-[-0.06em] sm:text-7xl md:text-8xl">
                  Local inference,<br />within <em className="font-serif font-normal">your budget.</em>
                </h1>
                <p className="mt-6 max-w-xl text-lg leading-relaxed text-graphite">{project.description}</p>
                <div className="mt-8 flex flex-wrap items-center gap-4">
                  <Link href="/docs" className="border border-ink bg-ink px-5 py-3 font-medium text-paper hover:opacity-85">Get started</Link>
                  <a href={project.repo} className="border border-rules px-5 py-3 font-medium hover:border-ink">GitHub ↗</a>
                </div>
              </div>
              <aside className="border-t border-rules pt-5 md:col-span-4 md:border-l md:border-t-0 md:pl-6 md:pt-0">
                <p className="index-label">Target hardware</p>
                <div className="mt-3 space-y-3">
                  {project.profiles.filter((p, i, all) => all.findIndex(q => q.arch === p.arch) === i).map(p => (
                    <div key={p.arch} className="flex items-baseline justify-between gap-3 border-b border-rules pb-3">
                      <span className="text-sm font-medium">{p.hardware}</span>
                      <code className="text-xs text-graphite">{p.arch}</code>
                    </div>
                  ))}
                </div>
                <p className="mt-5 font-mono text-xs leading-relaxed text-graphite">C++17 / CUDA · uv · OpenAI API<br />Default port {project.port}</p>
              </aside>
            </div>
          </div>
        </section>

        <section id="serving" className="border-b border-rules py-12 md:py-16">
          <div className="editorial-container">
            <SectionTitle index="02 / Quickstart" title="From source to chat" />
            <div className="grid gap-10 md:grid-cols-2">
              <div>
                <h3 className="font-semibold">Install and build</h3>
                <p className="mt-2 text-sm text-graphite">Install uv, the CUDA Toolkit, a compatible NVIDIA driver and a C++17 toolchain first.</p>
                <Code>{project.setup}</Code>
                <div className="divide-y divide-rules border-y border-rules">
                  {project.profiles.map(p => (
                    <div key={p.backend + p.arch} className="py-3">
                      <p className="text-sm font-medium">{p.hardware} / {p.backend}</p>
                      <pre className="mt-1 overflow-x-auto font-mono text-xs text-graphite">{p.build}</pre>
                    </div>
                  ))}
                </div>
                <p className="mt-4 text-sm text-graphite">Prepare local model weights and tokenizers using the <Link className="underline underline-offset-4" href="/docs/models-and-formats">model guide</Link>.</p>
              </div>
              <div>
                <h3 className="font-semibold">Start serving</h3>
                <Code>{project.serve}</Code>
                <p className="text-sm leading-relaxed text-graphite">Open <a href={endpoint} className="font-mono text-cobalt-deep underline underline-offset-4">{endpoint}</a> on the machine running the server. Chat and the OpenAI-compatible API share this endpoint.</p>
                <h3 className="mt-6 font-semibold">Dual-model GB10</h3>
                <Code>{project.dual}</Code>
                <p className="text-sm leading-relaxed text-graphite">Model selection, streamed responses, browser-tab history, system/light/dark themes and expandable response metrics. No separate chat service.</p>
                <Link href="/docs/serving-and-clients" className="mt-5 inline-block text-sm font-semibold text-cobalt-deep">Serving reference ↗</Link>
              </div>
            </div>
          </div>
        </section>

        <section id="performance" className="border-b border-rules py-12 md:py-16">
          <div className="editorial-container">
            <SectionTitle index="03 / Evidence" title="Recorded performance" />
            <div className="mb-6 flex flex-wrap items-center justify-between gap-3 border border-ink bg-paper-alt px-4 py-3 font-mono text-xs">
              <span className="font-semibold text-ink">PINNED · {project.benchmark_config.release}</span>
              <span className="text-graphite">Context: <strong className="text-ink">{project.benchmark_config.context}</strong> · Max output: <strong className="text-ink">{project.benchmark_config.max_tokens}</strong></span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[680px] border-collapse text-left text-sm">
                <thead className="border-y border-rules bg-paper-alt text-graphite">
                  <tr>{['Hardware / model', 'Prefill', 'Decode', 'Memory'].map(label => <th key={label} scope="col" className="p-3 font-medium">{label}</th>)}</tr>
                </thead>
                <tbody>
                  {project.profiles.map(p => (
                    <tr key={p.backend + p.arch} className="border-b border-rules">
                      <th scope="row" className="p-3 align-top font-medium"><div>{p.hardware}</div><div className="mt-1 text-xs font-normal text-graphite">{p.model}</div></th>
                      <td className="p-3 align-top font-mono tabular-nums">{p.prefill}</td>
                      <td className="p-3 align-top font-mono tabular-nums">{p.decode}</td>
                      <td className="p-3 align-top text-graphite">{p.memory}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="mt-4 max-w-3xl text-sm leading-relaxed text-graphite">{project.measurement_note}</p>
            <Link href="/docs/benchmarks" className="mt-5 inline-block text-sm font-semibold text-cobalt-deep">Receipts and reproduction ↗</Link>
          </div>
        </section>

        <section id="architecture" className="border-b border-rules py-12 md:py-16">
          <div className="editorial-container grid gap-10 md:grid-cols-12">
            <div className="md:col-span-5">
              <SectionTitle index="04 / Architecture" title="Built for constraints" />
              <Link href="/docs/architecture" className="text-sm font-semibold text-cobalt-deep">Architecture reference ↗</Link>
            </div>
            <ol className="divide-y divide-rules border-y border-rules md:col-span-7">
              {project.features.map((feature, i) => (
                <li key={feature} className="flex gap-4 py-5">
                  <span className="font-mono text-sm text-cobalt-deep">{String(i + 1).padStart(2, '0')}</span>
                  <span className="leading-relaxed">{feature}</span>
                </li>
              ))}
            </ol>
          </div>
        </section>
        <section id="research" className="border-b border-rules py-12 md:py-16">
          <div className="editorial-container grid gap-8 md:grid-cols-12 md:items-center">
            <div className="md:col-span-7">
              <SectionTitle index="05 / Research notebook" title="Inference under constraint" />
              <p className="max-w-xl leading-relaxed text-graphite">Memory placement, quantization, speculative execution and the limits of throughput measurements.</p>
            </div>
            <div className="md:col-span-5 md:text-right"><Link href="/research/inference-under-constraint" className="inline-block border border-ink px-5 py-3 font-medium hover:bg-paper-alt">Read the notebook ↗</Link></div>
          </div>
        </section>
        <section className="py-12 md:py-16">
          <div className="editorial-container">
            <SectionTitle index="06 / Reference" title="Documentation" />
            <div className="grid gap-x-10 md:grid-cols-2">
              {project.docs.map(doc => (
                <Link key={doc.slug} href={'/docs/' + doc.slug} className="group flex items-center justify-between gap-4 border-t border-rules py-4 hover:text-cobalt-deep">
                  <div><div className="font-semibold">{doc.title}</div><div className="mt-1 text-sm text-graphite">{doc.description}</div></div>
                  <span aria-hidden="true" className="text-graphite group-hover:text-cobalt-deep">↗</span>
                </Link>
              ))}
            </div>
          </div>
        </section>
      </main>
      <footer className="border-t border-rules py-8">
        <div className="editorial-container flex flex-wrap items-center justify-between gap-4 text-sm text-graphite">
          <span className="font-mono">zako / v{project.version}</span>
          <a href={project.repo + '/blob/main/LICENSE'} className="underline underline-offset-4">GPLv3 + CUDA linking exception</a>
        </div>
      </footer>
    </div>
  );
}
