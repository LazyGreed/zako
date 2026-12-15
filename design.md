# Design System — Living Notebook

A reusable visual and interaction specification derived from [kosal.dev / Living Notebook](https://github.com/LazyGreed/lazygreed.github.io). Apply this system to websites, product interfaces, documentation, developer tools, and research publications without importing portfolio-specific content.

## 1. Design direction

**Editorial, archival, technical, experimental.** A contemporary research notebook: tactile paper surfaces, high-contrast ink, architectural rules, oversized typography, and precise cobalt accents. Interface feels authored and engineered rather than assembled from a generic component kit.

- Support **System, Light, and Dark** as first-class preferences. Light mode uses warm paper and dark ink; dark mode uses charcoal paper and warm pale ink. Preserve the same editorial identity, geometry, hierarchy, and cobalt accent in both. Do not mix unrelated light and dark sections for visual variety.
- Establish hierarchy through type, alignment, scale, and whitespace before adding containers or decoration.
- Use asymmetric editorial compositions with a disciplined underlying grid.
- Prefer meaningful, original diagrams, real interface previews, and measured results over illustrative filler.
- Make interaction discoverable through restrained motion, clear labels, and visible state changes.
- Keep the visual language consistent across pages; vary composition according to the content.

**Transfer rule:** preserve the visual system, not the original hero sentence, personal identity, project names, research graph taxonomy, or page architecture. Use the destination project's own information architecture, terminology, and evidence. Do not redesign working features or change the underlying stack solely to adopt this design.

## 2. Color

### Core palette

| Token | Light | Dark | Usage |
| --- | --- | --- | --- |
| `paper` | `#F7F7F2` | `#17191B` | Canvas, primary surfaces, inputs |
| `paper-alt` | `#EFEFE8` | `#202326` | Figure wells, selected rows, table headers, inset panels |
| `ink` | `#17191B` | `#F1F1EB` | Headlines, body text, primary actions, strong borders |
| `cobalt` | `#485BFF` | `#8896FF` | Active states, focus, diagram highlights, editorial emphasis |
| `cobalt-deep` | `#3548D5` | `#A6B0FF` | Accessible small accent text and links; name retained for compatibility |
| `graphite` | `#656A67` | `#A9AEAA` | Metadata, captions, secondary labels |
| `rules` | `#DCDDD5` | `#373C3B` | Hairline dividers, table rules, decorative borders |

Use color semantically. Cobalt is the singular identity accent; not every title, border, icon, and button needs it. Use ink for readable content and large primary actions. Reserve secondary surfaces for functional grouping. Translucent paper-alt is appropriate for diagram wells, not stacked glass layers. Token names describe semantic roles, not fixed hues: in dark mode, paper is charcoal, ink is pale, and cobalt-deep becomes a lighter accent for readable prose.

### Contrast

Ratios below calculated from the exact solid sRGB colors. Small text requires at least 4.5:1; meaningful non-text boundaries and indicators require at least 3:1 against adjacent colors.

| Foreground | Light / paper | Light / paper-alt | Dark / paper | Dark / paper-alt |
| --- | ---: | ---: | ---: | ---: |
| Ink | 16.40:1 | 15.26:1 | 15.55:1 | 13.93:1 |
| Graphite | 5.13:1 | 4.77:1 | 7.82:1 | 7.01:1 |
| Cobalt | 4.64:1 | 4.31:1 | 6.59:1 | 5.91:1 |
| Deep cobalt | 6.43:1 | 5.98:1 | 8.63:1 | 7.73:1 |
| Rules | 1.27:1 | 1.18:1 | 1.57:1 | 1.41:1 |

Use deep cobalt for normal-sized accent text on paper-alt in light mode; prefer it for small accent text in both modes. Rules are decorative and must not be the sole visual indicator of a required input boundary or interactive state. Primary ink-filled buttons use paper text in both modes; cobalt-filled actions use paper text only when contrast passes. Recheck contrast after opacity, overlays, or color mixing. If product semantics require warning/error/success colors, introduce theme-specific variants sparingly, with text or icons and independently validated contrast; they are extensions, not brand accents.

### Theme preference

| Preference | Effective appearance |
| --- | --- |
| System (default) | Follow `prefers-color-scheme`; update immediately when the OS changes. |
| Light | Always use the light palette, regardless of OS setting. |
| Dark | Always use the dark palette, regardless of OS setting. |

- Store the **preference**, not the resolved appearance, as `system`, `light`, or `dark`. Use `system` when no valid preference exists. Explicit overrides persist across reloads and navigation until changed.
- Provide a clearly labeled three-option control in the header utility menu or settings. Make the selected preference visible and keyboard accessible. System remains selected even when the OS appearance changes.
- Apply the persisted preference to the root before the first paint where possible; avoid flashing the wrong theme. If storage or JavaScript is unavailable, use the OS preference and degrade gracefully.
- Apply the effective `color-scheme` to native controls, scrollbars, and browser-rendered UI. All surfaces, text, focus indicators, code, diagrams, menus, dialogs, and status colors must use theme-aware tokens rather than fixed light-mode hex values.
- Preserve layout, focus, scroll position, and in-progress input when changing appearance. Never reload the page solely to switch themes.
- Treat theme switching as a local appearance change: no cross-fade over the whole page, no mandatory animation, and no preference tracking or network request solely for the theme.

## 3. Typography

| Role | Family | Weights | Character |
| --- | --- | --- | --- |
| Sans | Instrument Sans | 400, 500, 600, 700 | Neutral, precise UI and editorial headings |
| Serif | Instrument Serif | 400, italic | Expressive emphasis, quotations, selected display words |
| Mono | IBM Plex Mono | 400, 500 | Indices, metadata, labels, code, technical figures |

Fallbacks: system sans-serif; Georgia / Times New Roman; ui-monospace / SFMono-Regular / Menlo. For Khmer or other scripts unsupported by the preferred Latin families, provide a script-appropriate font fallback with adequate line height; never force Latin typography metrics onto another script.

### Type hierarchy

| Element | Size | Line height / tracking | Treatment |
| --- | --- | --- | --- |
| Hero display | `clamp(2.5rem, 8.4vw, 8.1rem)` | `0.91` / `-0.045em` | Sans 700, short deliberate lines |
| Page title | 40–72px | `0.96–1.08` / `-0.035em` to `-0.04em` | Sans 700 |
| Section headline | 30–42px | approx. `1.05–1.2` / `-0.03em` | Sans 700 |
| Article H2 | 24–30px | approx. `1.2` / `-0.025em` | Sans 700 |
| Article H3 | 20px | approx. `1.3` | Sans 600 |
| Body | 17px | `1.6` | Sans 400 |
| Long-form body | 17–18px | `1.75–1.78` | Sans 400 |
| UI text | 16px | `1.5` | Sans 400–600 |
| Metadata / captions | 14px | `1.5` | Mono or sans, graphite |
| Editorial pull quote | 24–30px | `1.35` | Serif italic |

The base `xs`, `sm`, and `base` tokens deliberately resolve to 14, 16, and 17px. Do not silently inherit a framework's smaller defaults.

- Set hero and editorial headings with `text-wrap: balance` when wrapping is preferable to manually designed lines.
- Use one serif italic accent word or phrase in a display headline when emphasis is meaningful. Do not alternate fonts for every line or paragraph.
- Use uppercase monospace for structural labels: `01 / OVERVIEW`, `FIG. 02`, `ARCHITECTURE`, or `VERSION / 0.1.0`. Tracking: `0.06em–0.12em`.
- Prefer sentence case for navigation, buttons, form labels, prose, and conventional headings.
- Use `font-variant-numeric: tabular-nums` for comparisons, counts, timings, and aligned numeric columns.
- Long-form English prose: 54–68ch reading measure (up to 76ch for the article region). Start-align on narrow screens; justify at 1024px and above only with effective language-specific hyphenation. Do not justify navigation, form text, short labels, or data tables. Keep ragged-right text where justification harms script readability.

## 4. Layout and spacing

### Editorial grid

- Maximum outer container: **1440px**, centered, full width.
- Horizontal padding: **20px** below 768px; **32px** at 768px; **48px** at 1024px; **72px** at 1280px.
- Use 12 columns on large layouts. Typical spans: 8/4 hero, 5/7 feature, 3/9 article TOC/content, 6/6 paired feature.
- Stack to one column on mobile; introduce two columns only when both remain comfortably readable.
- Use `min-width: 0` for flexible grid and flex children. Scroll wide technical content locally, never the whole page.
- Section padding: 64px mobile, 112px desktop. Tighter utility sections may use 40–80px.
- Use a 4px spacing unit. Typical spacing: 8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 112px.

### Composition

Organize a substantial page as: compact navigation → context/index line → editorial headline → summary or actionable controls → evidence/primary content → related information → colophon.

Do not impose this sequence on every page. A settings page or task-focused tool should prioritize controls and outcomes rather than repeat a marketing hero.

- Anchor alignment across sections with common outer margins and rules.
- Use whitespace as grouping. Avoid wrapping every section in a card.
- Prefer an ordered list/archive for equivalent items; feature one important item asymmetrically when the hierarchy is real.
- Full-bleed backgrounds are unnecessary: extend section rules where useful, keep content aligned inside the common container.

## 5. Surfaces and geometry

The characteristic geometry is flat and square-edged.

- Default border: `1px solid var(--rules)`.
- Strong boundary: `1px solid var(--ink)` (for dialogs, meaningful input outlines, or selected structural elements).
- Emphasis rule: `2px solid var(--cobalt)`, usually on the left of a finding, metric, or callout.
- Default corner radius: `0`. Small functional rounding may be introduced only when native behavior or an established domain convention requires it.
- Default elevation: none. Use layering, surface tone, and outlines; no routine drop shadows or blur.
- Modal backdrop: `var(--scrim)` (dark neutral at 35% opacity in light mode and black at 65% in dark mode). Dialog is paper with a strong ink border.
- Use the paper-alt surface to separate a figure or nested region; never build nested decorative card stacks.

Technical diagrams may use a subtle 24px square grid, made from 1px theme-aware rules at 45% opacity (`var(--diagram-rule)`). Keep this background confined to figures or a justified technical visualization. Do not tile the entire site.

## 6. Components and interaction states

Use semantic HTML and adapt existing accessible components rather than replacing their behavior. The source portfolio has navigation, lists, figure frames, callouts, filters, and a command menu. The form/button/table defaults below extend that vocabulary for other products.

| Component | Default design |
| --- | --- |
| Header | Sticky, theme-aware paper, wordmark at left, quiet navigation, utility/search at right. Add a hairline and reduce vertical padding on scroll. |
| Theme preference | Labeled System / Light / Dark radio group or equivalent menu, selected state visible without color alone; place alongside utilities or in settings. |
| Navigation | Graphite inactive, ink active, thin cobalt underline. Use `aria-current` for active routes. Collapse into labeled mobile menu. |
| Section index | Uppercase mono label, optional right-aligned text action, bottom hairline, 16px bottom padding. |
| Text link | Ink with cobalt underline offset by 4px, or deep cobalt underline in prose. Hover changes emphasis; meaning never depends on hover. |
| Primary button | Ink fill, paper text, 1px ink border; square; concise verb-led label. Cobalt may be used for the key action if contrast passes. |
| Secondary button | Paper fill, ink text, 1px ink border; on hover use paper-alt. |
| Tertiary action | Underlined text or labeled outline icon; no unnecessary box. |
| Input/select | Paper fill, visible strong boundary, persistent label, explicit help/error text; focus outline in cobalt. |
| Tabs/filters | Flat text or outlined square controls. Cobalt rule or clear fill plus label for selected state. Show counts only when meaningful. |
| Data table | Paper canvas, paper-alt header, hairline row separators, 10–14px vertical / 16px horizontal cell padding. Align comparable numbers to the right. |
| List/archive row | Index and metadata, strong title, short summary, optional trailing arrow; separate with rules, not repeated rounded cards. |
| Metric | Small label, large tabular value, explicit unit or baseline, optional cobalt left rule; no ornamental KPI tile. |
| Callout | Paper-alt, cobalt left rule, clear title, concise explanation. Use semantic warning styling only when needed. |
| Figure | Paper frame, hairline border, mono figure ID/type header, 16–24px content padding, bottom caption. |
| Code / terminal | Paper-alt or paper, monospace, readable wrapping/scrolling, labeled copy control, hairline header. Use contrast-validated syntax colors for each theme. Preserve actual syntax and output. |
| Command palette | Centered, square paper dialog (approx. 576px max width), search, ruled result rows, keyboard hints, focus trap. Cmd/Ctrl+K when useful. |
| Empty state | Direct description of missing data and a meaningful reset/retry action. No decorative mascot or vague filler. |
| Loading | Reserve layout space; show stable skeletons or a clear progress/status message. No blocking animation when data is available. |
| Error | Describe what failed, why if known, and what can be done next. Preserve input and recovery paths. |

Use at least 44px target dimensions for primary touch controls. Keep decorative icon sizes around 14–20px and use consistent outlined iconography (Lucide is the portfolio's reference). Label icon-only buttons; arrows are navigation affordances, not universal decoration. Avoid multiple competing primary actions in the same decision context.

## 7. Diagrams, research, and data

Technical figures are part of the identity, not decoration. Explain mechanisms, relationships, measured performance, or workflow state with purpose-built vector graphics or semantic HTML.

- Draw structures in ink, use graphite for labels, rules for scaffolding, cobalt for the active path or primary series. Bind SVG fills/strokes, chart axes, legends, grids, and tooltips to theme tokens. Canvas-based charts must redraw when the effective theme changes, including OS changes in System mode. Use theme-specific assets when needed; do not indiscriminately invert screenshots, photographs, logos, or scientific figures.
- Use precise strokes, readable labels, restrained arrows, and clear node relationships. Include a legend if encodings are not obvious.
- Use original figures rather than generic gradients, floating geometric artwork, stock AI imagery, or ungrounded illustrations.
- Place figures in the standard frame: `FIG. 01 / SYSTEM ARCHITECTURE`, graphic, explanatory caption.
- Use horizontal bars for discrete comparisons; interval plots when uncertainty matters; line plots for ordered change. Include units, scale, sample counts and evidence provenance where applicable. Never invent values.
- Distinguish active and inactive edges with stroke weight, labels, or patterns as well as color.
- Interactive visualizations must offer keyboard operation and a useful textual equivalent. A responsive node list can replace complex graphs on mobile.
- Render equations in native MathML where supported, or an accessible math renderer. Preserve semantics and provide horizontally scrollable wrappers for wide equations; never shrink mathematics into unreadability.
- Do not force a diagram into a page that needs only prose or controls.

## 8. Motion

Motion provides a sense of precision and exploration. Use it to explain a transition, show a relationship, or make a selected state unmistakable.

| Motion | Reference timing |
| --- | --- |
| Link/icon hover | 150–200ms |
| Navigation underline/header density | 200ms |
| Small pointer accent | 220ms |
| Figure hover lift | 300ms, approx. 2px |
| Section reveal | 450ms, 8–12px offset |
| Hero line reveal | 650–720ms, staggered |

- Signature easing: `cubic-bezier(0.16, 1, 0.3, 1)`.
- Secondary reveal easing: `cubic-bezier(0.22, 1, 0.36, 1)`.
- Hero motion may reveal deliberate text lines through clipped masks; do not make the headline depend on a successful animation to become visible.
- Pointer-responsive accents, if useful, should move only a few pixels (source: max ±5px). Avoid layout thrashing and avoid attaching hover-dependent behavior to essential content.
- Animate transforms and opacity where possible; use color and border transitions for direct UI feedback. Avoid expensive perpetual canvas effects unless they are essential to the product. Theme changes should resolve immediately; do not add global transitions to every surface or trigger entrance animations again.
- Honor `prefers-reduced-motion` in both CSS and animation libraries. Disable parallax, automatic cycling, smooth scrolling, and entrance movement; show final content immediately.

## 9. Apply to different project types

| Project | Adaptation |
| --- | --- |
| Landing / open-source website | One editorial promise, short explanatory copy, original system illustration, clear installation/docs action, concrete capabilities and evidence. |
| Documentation | Compact header, left navigation, reading column (54–68ch), optional right TOC, numbered figures, quiet code blocks. Preserve search and existing documentation navigation. |
| Developer dashboard | Compact header and panels, ruled tables, monospace metadata and logs, explicit status labels; skip oversized hero and decorative animation. |
| Research article | Context line, editorial title, summary, sticky TOC on desktop, readable prose, equations, figures, evidence and limitations. |
| Transactional web app | Task-first layout, visible form hierarchy, explicit feedback, minimal visual ornament, accessible controls. |

Do not copy the portfolio's navigation labels, personal monogram, project thumbnails, or graph without a domain-specific reason. Choose the smallest subset of the system needed by the product.

## 10. Implementation starter

Framework-neutral CSS. Integrate into the existing styling architecture, map framework tokens to these values, and remove conflicting defaults. No requirement to migrate to React or Tailwind. Load the preferred fonts locally or via your existing approved font pipeline; subset and use `font-display: swap` where supported.

```css
:root {
  color-scheme: light;
  --paper: #F7F7F2;
  --paper-alt: #EFEFE8;
  --ink: #17191B;
  --cobalt: #485BFF;
  --cobalt-deep: #3548D5;
  --graphite: #656A67;
  --rules: #DCDDD5;
  --scrim: rgb(23 25 27 / 35%);
  --selection: rgb(72 91 255 / 15%);
  --diagram-rule: rgb(220 221 213 / 45%);

  --font-sans: "Instrument Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  --font-serif: "Instrument Serif", Georgia, "Times New Roman", serif;
  --font-mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace;

  --text-xs: 0.875rem;
  --text-sm: 1rem;
  --text-base: 1.0625rem;
  --container: 1440px;
  --gutter: 20px;
  --section-space: 64px;
  --radius: 0;
  --ease-out: cubic-bezier(0.16, 1, 0.3, 1);
  --motion-fast: 150ms;
  --motion-normal: 200ms;
}

/* Explicit Dark. Explicit Light uses the base palette above. */
:root[data-theme="dark"] {
  color-scheme: dark;
  --paper: #17191B;
  --paper-alt: #202326;
  --ink: #F1F1EB;
  --cobalt: #8896FF;
  --cobalt-deep: #A6B0FF;
  --graphite: #A9AEAA;
  --rules: #373C3B;
  --scrim: rgb(0 0 0 / 65%);
  --selection: rgb(136 150 255 / 22%);
  --diagram-rule: rgb(55 60 59 / 45%);
}

/* System mode, including no-JavaScript and no-preference fallback. */
@media (prefers-color-scheme: dark) {
  :root:not([data-theme]), :root[data-theme="system"] {
    color-scheme: dark;
    --paper: #17191B;
    --paper-alt: #202326;
    --ink: #F1F1EB;
    --cobalt: #8896FF;
    --cobalt-deep: #A6B0FF;
    --graphite: #A9AEAA;
    --rules: #373C3B;
    --scrim: rgb(0 0 0 / 65%);
    --selection: rgb(136 150 255 / 22%);
    --diagram-rule: rgb(55 60 59 / 45%);
  }
}

*, *::before, *::after { box-sizing: border-box; }
html { background: var(--paper); color: var(--ink); }
body {
  margin: 0;
  background: var(--paper);
  color: var(--ink);
  font-family: var(--font-sans);
  font-size: var(--text-base);
  line-height: 1.6;
  -webkit-font-smoothing: antialiased;
}
button, input, textarea, select { font: inherit; }
::selection { background: var(--selection); color: var(--ink); }
:focus-visible { outline: 2px solid var(--cobalt); outline-offset: 3px; }

.editorial-container {
  width: 100%;
  max-width: var(--container);
  margin-inline: auto;
  padding-inline: var(--gutter);
}
.editorial-headline { text-wrap: balance; }
.display-title {
  font-size: clamp(2.5rem, 8.4vw, 8.1rem);
  font-weight: 700;
  letter-spacing: -0.045em;
  line-height: 0.91;
}
.display-emphasis {
  font-family: var(--font-serif);
  font-style: italic;
  font-weight: 400;
  letter-spacing: -0.025em;
  color: var(--cobalt);
}
.index-label {
  font: 400 var(--text-xs)/1.5 var(--font-mono);
  text-transform: uppercase;
  letter-spacing: 0.12em;
  color: var(--graphite);
}
.article-prose {
  max-width: 68ch;
  text-align: start;
  overflow-wrap: anywhere;
  font-size: var(--text-base);
  line-height: 1.78;
}
.tabular-nums { font-variant-numeric: tabular-nums; }
.technical-figure {
  min-width: 0;
  border: 1px solid var(--rules);
  background: var(--paper);
}
.diagram-grid {
  background-image:
    linear-gradient(to right, var(--diagram-rule) 1px, transparent 1px),
    linear-gradient(to bottom, var(--diagram-rule) 1px, transparent 1px);
  background-size: 24px 24px;
}
.scroll-region { min-width: 0; max-width: 100%; overflow-x: auto; }

@media (min-width: 768px) {
  :root { --gutter: 32px; --section-space: 112px; }
}
@media (min-width: 1024px) {
  :root { --gutter: 48px; }
  .article-prose:lang(en) {
    text-align: justify;
    text-justify: inter-word;
    hyphens: auto;
    text-align-last: start;
  }
}
@media (min-width: 1280px) {
  :root { --gutter: 72px; }
}
@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto !important; }
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
  }
}
```

### Theme initialization and controls

Place this minimal script in the document head before theme-dependent stylesheets, or use the destination framework's equivalent pre-paint initialization. Use a CSP nonce or permitted blocking external script when required. The storage key is an example; namespace it for the destination project.

```html
<script>
  (() => {
    const valid = ["system", "light", "dark"];
    let preference = "system";
    try {
      const saved = localStorage.getItem("living-notebook.theme");
      if (valid.includes(saved)) preference = saved;
    } catch {
      // Storage unavailable: System remains the default.
    }
    document.documentElement.dataset.theme = preference;
  })();
</script>
```

Use native radios or an accessible equivalent:

```html
<fieldset id="theme-preference">
  <legend>Appearance</legend>
  <label><input type="radio" name="theme" value="system" checked> System</label>
  <label><input type="radio" name="theme" value="light"> Light</label>
  <label><input type="radio" name="theme" value="dark"> Dark</label>
</fieldset>
```

Initialize the controls after they exist in the DOM. This example persists explicit changes, synchronizes open tabs when storage is available, and keeps the selected preference separate from the effective appearance. For SSR frameworks, integrate the same preference into the existing rendering and hydration strategy instead of duplicating state.

```js
const root = document.documentElement;
const key = "living-notebook.theme";
const valid = ["system", "light", "dark"];
const group = document.getElementById("theme-preference");

function applyTheme(value, persist = false) {
  const preference = valid.includes(value) ? value : "system";
  root.dataset.theme = preference;
  group?.querySelectorAll('input[name="theme"]').forEach(input => {
    input.checked = input.value === preference;
  });
  if (persist) {
    try {
      localStorage.setItem(key, preference);
    } catch {
      // Appearance still changes for the current document.
    }
  }
}

applyTheme(root.dataset.theme);
group?.addEventListener("change", event => {
  if (event.target.matches('input[name="theme"]')) {
    applyTheme(event.target.value, true);
  }
});

window.addEventListener("storage", event => {
  if (event.key === key || event.key === null) {
    applyTheme(event.key === null ? "system" : event.newValue);
  }
});
```

CSS resolves System mode automatically through its media query; no JavaScript OS listener is needed for ordinary CSS-rendered content. Imperative charts, canvases, or theme-aware renderers should subscribe to both preference changes and `matchMedia("(prefers-color-scheme: dark)")` changes, and use the resolved appearance only for rendering:

```js
function effectiveTheme() {
  const preference = root.dataset.theme;
  return preference === "light" || preference === "dark"
    ? preference
    : matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}
```

### Framework integration

For Tailwind CSS v4, map utilities to the runtime variables inside `@theme inline` rather than copying the light palette as static values:

```css
@theme inline {
  --color-paper: var(--paper);
  --color-paper-alt: var(--paper-alt);
  --color-ink: var(--ink);
  --color-cobalt: var(--cobalt);
  --color-cobalt-deep: var(--cobalt-deep);
  --color-graphite: var(--graphite);
  --color-rules: var(--rules);
}
```

Map typography tokens too. Prefer semantic utilities such as `bg-paper` and `text-ink` so explicit overrides and System mode share the same component styles. If using Fumadocs or a component library, connect its theme provider to the same three-state preference and override its semantic background, foreground, muted, accent, border, radius, and focus tokens instead of fighting individual component styles. Libraries requiring a resolved light/dark flag should receive the effective appearance, not a separate persisted preference. Keep semantic HTML, navigation, and accessibility behaviors intact.

## 11. Content and quality bar

### Do

- Write specific, literal headings and concise interface copy. Prefer actual feature names, outcomes, limitations, and examples to generic promotional claims.
- Use existing product data, screenshots, benchmarks, diagrams, and code as evidence.
- Let the main action and most important content dominate. Make secondary actions visually quiet.
- Keep responsive hierarchy, keyboard focus, hover, active, disabled, empty, loading, and error states coherent.

### Avoid

- Generic SaaS landing-page formulas: indiscriminate badge eyebrows, centered marketing copy everywhere, equally weighted feature-card grids, oversized CTA pills.
- Glassmorphism, gradients, glowing orbs, neon, heavy shadows, rounded-card walls, fake terminal windows, gratuitous texture, or animated background noise.
- Placeholder marketing phrases, fake testimonials, inflated metrics, fictional integration logos, meaningless diagrams, and explanatory copy that repeats headings.
- Tiny low-contrast metadata, excessive uppercase, excessive tracking in body text, constant motion, and mobile layouts that simply shrink desktop compositions.

## 12. Acceptance checklist

Before shipping a new interface under this system:

- [ ] Use the exact light and dark core palettes, font roles, and shared semantic tokens. No conflicting default theme, hard-coded light surfaces, or inaccessible dark-mode text.
- [ ] Verify the theme matrix: System under light and dark OS settings; Light under both OS settings; Dark under both OS settings. Switching the OS theme updates System immediately and does not override Light or Dark.
- [ ] Check preference persistence across reloads and navigation, synchronization across tabs, invalid/unavailable storage, and no-JavaScript System fallback. Check first paint for theme flash and preserve layout, focus, and form input when switching.
- [ ] Verify both themes for native controls, menus, dialogs, overlays, charts, syntax highlighting, image legibility, and every interaction/status state.
- [ ] Validate contrast in both themes for actual composed colors, focus visibility, meaningful input boundaries, and text sizes.
- [ ] Check layouts at 360, 390, 768, 1024, and 1440px widths; no page-wide horizontal overflow or truncated essential controls.
- [ ] Test long titles, real data, localized content, and 200% zoom. Verify reading width, line breaks, and content density.
- [ ] All actions work with keyboard and touch. Dialogs trap focus, close with Escape, and restore focus. Use landmarks, a skip link, clear labels, and semantic headings.
- [ ] Reduced-motion mode retains every piece of content and operation without entrance animations, pointer motion, or automatic cycling.
- [ ] Figures include readable labels, accessible descriptions and meaningful captions; wide code, math, and tables scroll locally.
- [ ] Preserve existing routing, functionality, and project-specific requirements. Run the destination project's lint, build, tests, and interaction checks.
- [ ] Review rendered pages visually. Remove any decoration or interaction that adds cost without improving comprehension or utility.

## 13. Provenance and scope

Reference: [`LazyGreed/lazygreed.github.io`](https://github.com/LazyGreed/lazygreed.github.io), default branch inspected 2026-12-13.

Primary source files:

- [`src/index.css`](https://github.com/LazyGreed/lazygreed.github.io/blob/main/src/index.css) — palette, text tokens, fonts, reduced motion, grid, prose, math. Blob `4047b224014cf069ca629ab8ac78d7813747f74d`.
- [`index.html`](https://github.com/LazyGreed/lazygreed.github.io/blob/main/index.html) — loaded font families and weights, selection.
- [`EditorialContainer.tsx`](https://github.com/LazyGreed/lazygreed.github.io/blob/main/src/components/EditorialContainer.tsx) — width and gutters.
- [`HeroStatement.tsx`](https://github.com/LazyGreed/lazygreed.github.io/blob/main/src/components/HeroStatement.tsx) — hero scale, asymmetry, motion and accent typography.
- [`SectionHeading.tsx`](https://github.com/LazyGreed/lazygreed.github.io/blob/main/src/components/SectionHeading.tsx), [`SiteHeader.tsx`](https://github.com/LazyGreed/lazygreed.github.io/blob/main/src/components/SiteHeader.tsx), [`TechnicalFigure.tsx`](https://github.com/LazyGreed/lazygreed.github.io/blob/main/src/components/TechnicalFigure.tsx), [`CommandMenu.tsx`](https://github.com/LazyGreed/lazygreed.github.io/blob/main/src/components/CommandMenu.tsx) — component vocabulary.
- [`HomePage.tsx`](https://github.com/LazyGreed/lazygreed.github.io/blob/main/src/pages/HomePage.tsx), [`NoteArticlePage.tsx`](https://github.com/LazyGreed/lazygreed.github.io/blob/main/src/pages/NoteArticlePage.tsx) — layout, archive, metrics, article patterns.
- [`README.md`](https://github.com/LazyGreed/lazygreed.github.io/blob/main/README.md), [`docs/architecture.md`](https://github.com/LazyGreed/lazygreed.github.io/blob/main/docs/architecture.md) — design intent and implementation reference.

The original light palette, typography, gutters, section rhythm, motion timings, and documented component patterns reflect the inspected source. The dark palette, three-state theme preference, and accompanying implementation and acceptance criteria are new transferable design recommendations, not claims about the reference portfolio's implementation. Product-specific controls, semantic status guidance, multilingual fallback, and framework-neutral implementation are also transferable recommendations. Contrast ratios for both palettes were independently calculated from solid sRGB colors. No live browser visual audit or destination-project integration was performed.
