import { TechnicalFigure } from './TechnicalFigure';

export function ArchitectureDiagram() {
  return (
    <TechnicalFigure
      idLabel="FIG. 02"
      title="MEMORY TIERS & HYBRID SPECULATIVE PIPELINE"
      caption="Execution datapath in zako v0.1.0. HardwareProfile and AllocationLedger enforce hard VRAM, host RAM, and OMP thread budgets before kernel launch."
    >
      <svg
        viewBox="0 0 860 360"
        className="h-auto w-full min-w-[680px]"
        role="img"
        aria-label="System architecture diagram showing Prefix Cache LRU feeding io_uring O_DIRECT PLE and Dense layers, branching into VRAM/UVA/NVMe MoE Experts and QSA-Top2048 INT8 KV Cache, then converging into Hybrid DFlash2 and Prompt Lookup Speculative Decode with T=0 0-DIFF and T>0 Leviathan Rejection Sampling."
      >
        <defs>
          <marker
            id="arrow-ink"
            viewBox="0 0 10 10"
            refX="9"
            refY="5"
            markerWidth="6"
            markerHeight="6"
            orient="auto-start-reverse"
          >
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--ink)" />
          </marker>
          <marker
            id="arrow-cobalt"
            viewBox="0 0 10 10"
            refX="9"
            refY="5"
            markerWidth="6"
            markerHeight="6"
            orient="auto-start-reverse"
          >
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--cobalt)" />
          </marker>
        </defs>

        {/* Stage 1: Prefix Cache */}
        <rect
          x="16"
          y="24"
          width="210"
          height="78"
          fill="var(--paper)"
          stroke="var(--ink)"
          strokeWidth="1.25"
        />
        <rect x="16" y="24" width="3" height="78" fill="var(--cobalt)" />
        <text
          x="30"
          y="45"
          fill="var(--graphite)"
          fontFamily="var(--font-mono)"
          fontSize="10"
          letterSpacing="1"
        >
          STAGE 01 / INGEST
        </text>
        <text
          x="30"
          y="67"
          fill="var(--ink)"
          fontFamily="var(--font-sans)"
          fontSize="14"
          fontWeight="700"
        >
          Prefix Cache (LRU)
        </text>
        <text
          x="30"
          y="86"
          fill="var(--graphite)"
          fontFamily="var(--font-mono)"
          fontSize="10.5"
        >
          cached_tokens · 409.5K tok/s hit
        </text>

        {/* Arrow 1 -> 2 */}
        <line
          x1="226"
          y1="63"
          x2="274"
          y2="63"
          stroke="var(--cobalt)"
          strokeWidth="1.75"
          markerEnd="url(#arrow-cobalt)"
        />

        {/* Stage 2: PLE + Dense */}
        <rect
          x="278"
          y="24"
          width="310"
          height="78"
          fill="var(--paper)"
          stroke="var(--ink)"
          strokeWidth="1.25"
        />
        <text
          x="292"
          y="45"
          fill="var(--graphite)"
          fontFamily="var(--font-mono)"
          fontSize="10"
          letterSpacing="1"
        >
          STAGE 02 / EMBEDDING &amp; DENSE
        </text>
        <text
          x="292"
          y="67"
          fill="var(--ink)"
          fontFamily="var(--font-sans)"
          fontSize="14"
          fontWeight="700"
        >
          io_uring O_DIRECT PLE + Dense s8tc / LAMQ
        </text>
        <text
          x="292"
          y="86"
          fill="var(--graphite)"
          fontFamily="var(--font-mono)"
          fontSize="10.5"
        >
          QD=32 · 37.3x faster cold reads · 0 page-cache bloat
        </text>

        {/* Hardware Contract Rail (top right) */}
        <rect
          x="622"
          y="24"
          width="222"
          height="78"
          fill="var(--paper-alt)"
          stroke="var(--rules)"
          strokeWidth="1"
          strokeDasharray="4 3"
        />
        <text
          x="636"
          y="45"
          fill="var(--cobalt-deep)"
          fontFamily="var(--font-mono)"
          fontSize="10"
          letterSpacing="1"
        >
          GUARDRAIL / CONTRACTS
        </text>
        <text
          x="636"
          y="66"
          fill="var(--ink)"
          fontFamily="var(--font-sans)"
          fontSize="13"
          fontWeight="600"
        >
          AllocationLedger
        </text>
        <text
          x="636"
          y="85"
          fill="var(--graphite)"
          fontFamily="var(--font-mono)"
          fontSize="10"
        >
          Hard VRAM / RAM / OMP caps
        </text>
        <line
          x1="588"
          y1="63"
          x2="622"
          y2="63"
          stroke="var(--rules)"
          strokeWidth="1"
          strokeDasharray="3 3"
        />

        {/* Branch down from Stage 2 to Stage 3A & 3B */}
        <line x1="433" y1="102" x2="433" y2="128" stroke="var(--ink)" strokeWidth="1.5" />
        <line x1="215" y1="128" x2="645" y2="128" stroke="var(--ink)" strokeWidth="1.5" />
        <line
          x1="215"
          y1="128"
          x2="215"
          y2="148"
          stroke="var(--ink)"
          strokeWidth="1.5"
          markerEnd="url(#arrow-ink)"
        />
        <line
          x1="645"
          y1="128"
          x2="645"
          y2="148"
          stroke="var(--ink)"
          strokeWidth="1.5"
          markerEnd="url(#arrow-ink)"
        />

        {/* Stage 3A: MoE Experts */}
        <rect
          x="16"
          y="152"
          width="398"
          height="86"
          fill="var(--paper)"
          stroke="var(--ink)"
          strokeWidth="1.25"
        />
        <text
          x="30"
          y="173"
          fill="var(--graphite)"
          fontFamily="var(--font-mono)"
          fontSize="10"
          letterSpacing="1"
        >
          STAGE 03A / SPARSE COMPUTE
        </text>
        <text
          x="30"
          y="195"
          fill="var(--ink)"
          fontFamily="var(--font-sans)"
          fontSize="14"
          fontWeight="700"
        >
          MoE Experts (VRAM / UVA / NVMe)
        </text>
        <text
          x="30"
          y="214"
          fill="var(--graphite)"
          fontFamily="var(--font-mono)"
          fontSize="10.5"
        >
          sm_120a Grouped-GEMM (STACK:0 LOCAL:0)
        </text>
        <text
          x="30"
          y="229"
          fill="var(--graphite)"
          fontFamily="var(--font-mono)"
          fontSize="10.5"
        >
          sm_121a 10,240/10,240 experts resident &lt;30 GiB
        </text>

        {/* Stage 3B: QSA-Top2048 INT8 KV */}
        <rect
          x="446"
          y="152"
          width="398"
          height="86"
          fill="var(--paper)"
          stroke="var(--ink)"
          strokeWidth="1.25"
        />
        <text
          x="460"
          y="173"
          fill="var(--graphite)"
          fontFamily="var(--font-mono)"
          fontSize="10"
          letterSpacing="1"
        >
          STAGE 03B / 256K STATE &amp; ATTENTION
        </text>
        <text
          x="460"
          y="195"
          fill="var(--ink)"
          fontFamily="var(--font-sans)"
          fontSize="14"
          fontWeight="700"
        >
          QSA-Top2048 INT8 / Q8 KV Cache
        </text>
        <text
          x="460"
          y="214"
          fill="var(--graphite)"
          fontFamily="var(--font-mono)"
          fontSize="10.5"
        >
          Gated DeltaNet (GDN) + Hyper-Connections
        </text>
        <text
          x="460"
          y="229"
          fill="var(--graphite)"
          fontFamily="var(--font-mono)"
          fontSize="10.5"
        >
          262,144 ctx · 32,768 output · NIAH 24K / 64K / 128K
        </text>

        {/* Converge 3A & 3B -> Stage 4 */}
        <line x1="215" y1="238" x2="215" y2="256" stroke="var(--cobalt)" strokeWidth="1.75" />
        <line x1="645" y1="238" x2="645" y2="256" stroke="var(--cobalt)" strokeWidth="1.75" />
        <line x1="215" y1="256" x2="645" y2="256" stroke="var(--cobalt)" strokeWidth="1.75" />
        <line
          x1="430"
          y1="256"
          x2="430"
          y2="274"
          stroke="var(--cobalt)"
          strokeWidth="1.75"
          markerEnd="url(#arrow-cobalt)"
        />

        {/* Stage 4: Hybrid Speculative Decode */}
        <rect
          x="96"
          y="278"
          width="668"
          height="68"
          fill="var(--paper)"
          stroke="var(--cobalt)"
          strokeWidth="1.75"
        />
        <rect x="96" y="278" width="4" height="68" fill="var(--cobalt)" />
        <text
          x="114"
          y="298"
          fill="var(--cobalt-deep)"
          fontFamily="var(--font-mono)"
          fontSize="10"
          letterSpacing="1"
        >
          STAGE 04 / SPECULATIVE VERIFICATION
        </text>
        <text
          x="114"
          y="319"
          fill="var(--ink)"
          fontFamily="var(--font-sans)"
          fontSize="14.5"
          fontWeight="700"
        >
          Hybrid DFlash2 + Prompt Lookup · Streaming BF16-TC Capture (0.0 MiB extra VRAM)
        </text>
        <text
          x="114"
          y="337"
          fill="var(--graphite)"
          fontFamily="var(--font-mono)"
          fontSize="10.5"
        >
          T=0 Exact 0-DIFF Greedy Parity  ·  T&gt;0 Distribution-Exact Leviathan Rejection Sampling
        </text>
      </svg>
    </TechnicalFigure>
  );
}
