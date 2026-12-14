import { TechnicalFigure } from './TechnicalFigure';

const PREFILL_DATA = [
  {
    gpu: 'DGX Spark GB10',
    meta: 'sm_121a · 2K warm · NOSPEC',
    value: 4248,
    display: '4,248 tok/s',
    primary: true,
  },
  {
    gpu: 'RTX 5070 Ti 16 GB',
    meta: 'sm_120a · 16K · NOSPEC',
    value: 3085,
    display: '3,085 tok/s',
    primary: true,
  },
  {
    gpu: 'RTX 3050 6 GB',
    meta: 'sm_86 · Cyber-Q4_K_M · 24K',
    value: 228,
    display: '228 tok/s',
    primary: false,
  },
];

const DECODE_DATA = [
  {
    gpu: 'RTX 5070 Ti 16 GB',
    meta: 'sm_120a · Hybrid DFlash2 · T=0',
    minVal: 153,
    maxVal: 337,
    display: '153–337 tok/s',
    primary: true,
  },
  {
    gpu: 'DGX Spark GB10',
    meta: 'sm_121a · Hybrid DFlash2 · T=0',
    minVal: 98,
    maxVal: 160,
    display: '98–160 tok/s',
    primary: true,
  },
  {
    gpu: 'RTX 3050 6 GB',
    meta: 'sm_86 · DFLASH / HYBRID · T=0',
    minVal: 40.0,
    maxVal: 40.5,
    display: '40.0–40.5 tok/s',
    primary: false,
  },
];

export function PerformanceChart() {
  const prefillMax = 4500;
  const decodeMax = 360;
  const barX = 215;
  const barW = 475;

  return (
    <TechnicalFigure
      idLabel="FIG. 01"
      title="SELECTED PREFILL & SPECULATIVE DECODE MEASUREMENTS"
      caption="Repository-reported v0.1.0 measurements from different prompt lengths, quantizations, cache conditions and modes. GB10 and RTX 5070 Ti prefill are NOSPEC; RTX 3050 decode is 40.0 HYBRID / 40.5 DFLASH. Ranges are selected observations, not guaranteed floors or a controlled hardware ranking."
    >
      <svg
        viewBox="0 0 820 340"
        className="h-auto w-full min-w-[640px]"
        role="img"
        aria-label="Horizontal bar chart comparing verified prefill and T=0 speculative decode throughput across DGX Spark GB10, RTX 5070 Ti 16 GB, and RTX 3050 6 GB."
      >
        {/* Panel A: Prefill */}
        <text
          x="12"
          y="22"
          fill="var(--graphite)"
          fontFamily="var(--font-mono)"
          fontSize="11"
          letterSpacing="1.2"
        >
          A / PREFILL THROUGHPUT (TOK/S)
        </text>
        <line x1="12" y1="30" x2="808" y2="30" stroke="var(--rules)" strokeWidth="1" />

        {/* Scale ticks panel A */}
        {[0, 1500, 3000, 4500].map((tick) => {
          const x = barX + (tick / prefillMax) * barW;
          return (
            <g key={`pa-${tick}`}>
              <line
                x1={x}
                y1="36"
                x2={x}
                y2="146"
                stroke="var(--rules)"
                strokeWidth="1"
                strokeDasharray={tick === 0 ? undefined : '2 3'}
              />
              <text
                x={x}
                y="158"
                textAnchor="middle"
                fill="var(--graphite)"
                fontFamily="var(--font-mono)"
                fontSize="10"
              >
                {tick.toLocaleString()}
              </text>
            </g>
          );
        })}

        {PREFILL_DATA.map((row, idx) => {
          const y = 44 + idx * 34;
          const w = Math.max(8, (row.value / prefillMax) * barW);
          return (
            <g key={row.gpu}>
              <text
                x="12"
                y={y + 11}
                fill="var(--ink)"
                fontFamily="var(--font-sans)"
                fontSize="13"
                fontWeight="600"
              >
                {row.gpu}
              </text>
              <text
                x="12"
                y={y + 24}
                fill="var(--graphite)"
                fontFamily="var(--font-mono)"
                fontSize="10"
              >
                {row.meta}
              </text>
              <rect
                x={barX}
                y={y + 3}
                width={barW}
                height="18"
                fill="var(--paper-alt)"
                stroke="var(--rules)"
                strokeWidth="1"
              />
              <rect
                x={barX}
                y={y + 3}
                width={w}
                height="18"
                fill={row.primary ? 'var(--cobalt)' : 'var(--ink)'}
              />
              <text
                x={barX + barW + 12}
                y={y + 16}
                fill="var(--ink)"
                fontFamily="var(--font-mono)"
                fontSize="12"
                fontWeight="500"
              >
                {row.display}
              </text>
            </g>
          );
        })}

        {/* Panel B: Speculative Decode */}
        <text
          x="12"
          y="194"
          fill="var(--graphite)"
          fontFamily="var(--font-mono)"
          fontSize="11"
          letterSpacing="1.2"
        >
          B / SELECTED SPECULATIVE DECODE — T=0 (TOK/S)
        </text>
        <line x1="12" y1="202" x2="808" y2="202" stroke="var(--rules)" strokeWidth="1" />

        {[0, 120, 240, 360].map((tick) => {
          const x = barX + (tick / decodeMax) * barW;
          return (
            <g key={`pb-${tick}`}>
              <line
                x1={x}
                y1="208"
                x2={x}
                y2="318"
                stroke="var(--rules)"
                strokeWidth="1"
                strokeDasharray={tick === 0 ? undefined : '2 3'}
              />
              <text
                x={x}
                y="332"
                textAnchor="middle"
                fill="var(--graphite)"
                fontFamily="var(--font-mono)"
                fontSize="10"
              >
                {tick}
              </text>
            </g>
          );
        })}

        {DECODE_DATA.map((row, idx) => {
          const y = 216 + idx * 34;
          const wMax = Math.max(10, (row.maxVal / decodeMax) * barW);
          const wMin = Math.max(10, (row.minVal / decodeMax) * barW);
          return (
            <g key={row.gpu}>
              <text
                x="12"
                y={y + 11}
                fill="var(--ink)"
                fontFamily="var(--font-sans)"
                fontSize="13"
                fontWeight="600"
              >
                {row.gpu}
              </text>
              <text
                x="12"
                y={y + 24}
                fill="var(--graphite)"
                fontFamily="var(--font-mono)"
                fontSize="10"
              >
                {row.meta}
              </text>
              <rect
                x={barX}
                y={y + 3}
                width={barW}
                height="18"
                fill="var(--paper-alt)"
                stroke="var(--rules)"
                strokeWidth="1"
              />
              <rect
                x={barX}
                y={y + 3}
                width={wMax}
                height="18"
                fill={row.primary ? 'var(--cobalt)' : 'var(--ink)'}
                fillOpacity={row.minVal !== row.maxVal ? '0.32' : '1'}
              />
              <rect
                x={barX}
                y={y + 3}
                width={wMin}
                height="18"
                fill={row.primary ? 'var(--cobalt)' : 'var(--ink)'}
              />
              {row.minVal !== row.maxVal && (
                <line
                  x1={barX + wMax}
                  y1={y + 1}
                  x2={barX + wMax}
                  y2={y + 23}
                  stroke="var(--cobalt)"
                  strokeWidth="2"
                />
              )}
              <text
                x={barX + barW + 12}
                y={y + 16}
                fill="var(--ink)"
                fontFamily="var(--font-mono)"
                fontSize="12"
                fontWeight="500"
              >
                {row.display}
              </text>
            </g>
          );
        })}
      </svg>
    </TechnicalFigure>
  );
}
