# Product

## Users

ML and robotics data engineers who keep sensor data in object storage and train on
whichever host has a free GPU. Their fleets write millions of tiny camera, lidar and
telemetry files, and training straight from one object per file spends most of each
epoch on per-request overhead. They want a working reference they can read, run and
adapt, plus AI coding agents that extend it on their behalf.

## Product Purpose

A reference app for the "too many small files" problem, built on LitData's own
packing and streaming tools configured for Backblaze B2. It generates a labeled
synthetic sensor corpus (or adopts an existing raw prefix), packs it into LitData
chunks with `optimize`, reads any item by position, streams shuffled batches into a small
PyTorch model on CUDA, MPS or CPU, and measures packed reads against one request per
file. B2 holds the raw files, the chunks and the run reports in one bucket, so any
host with credentials streams the same dataset version without a copy step.

Success = an engineer packs a dataset, sees every item come back exactly once with
matching checksums, trains from it on their own host, and has a measured comparison to
show for the change. Out of scope: a custom packer or format, loaders other than
LitData, training to convergence, distributed training, and any claim about B2
service limits.

## Maturity and Support Boundary

This is a maintained open-source template/sample, not a complete hosted SaaS product.
It is built with production-minded controls and can be adapted for production use with
caution, but adopters own product-specific validation, security, deployment, and
operations. Repository defects and feature requests go through the public GitHub issue
tracker; B2 account, billing, service, and API questions go through Backblaze Support.
The template/sample itself is not covered by the Backblaze service level agreement,
and no SLA is provided for the repository software.

## Brand Personality

Confident, precise, quietly professional. Voice is direct and free of hype; numbers
are labelled "measured on this run", never promised. The interface should feel like a
modern developer tool: considered, calm, trustworthy, not a marketing showpiece.

## Anti-references

- **Generic AI/SaaS slop.** No gradient text, hero-metric templates, identical
  icon-card grids, tracked uppercase eyebrows, or decorative glassmorphism. These are
  the exact 2026 AI tells this kit exists to help builders avoid.
- **Over-branded / loud.** No heavy brand-color drenching, decorative motion, or flashy
  effects. It is scaffolding to be rebranded, not a hero page.
- **Toy / prototype feel.** No missing states, inconsistent components, or placeholder
  polish. Must read as polished, dependable scaffolding.
- **Enterprise-drab.** No Bootstrap-era gray boxes or dense-but-lifeless admin-panel
  look. Considered, like modern dev tools (Linear, GitHub Primer, Stripe).

## Design Principles

- **Practice what you preach.** The kit itself must model the engineering quality it
  asks agents to produce. Slop here propagates into every project built on it.
- **Neutral foundation, easy to rebrand.** Identity lives in tokens (`globals.css`) and
  one config file. Screens are built from the shared UI kit so a rebrand is a token
  swap, not a rewrite.
- **Earned familiarity over novelty.** Use standard, trusted affordances (top bar +
  side nav, command palette, data tables). The tool disappears into the task.
- **Every state is designed.** Default, hover, focus, active, disabled, loading (skeleton),
  empty (teaches the interface), and error (says what's wrong + offers retry) — never
  half-shipped.
- **Consistency is the feature.** One button vocabulary, one form-control set, one icon
  style across every screen. Divergence is a bug.

## Accessibility & Inclusion

Target **WCAG 2.1 AA**. Body text ≥ 4.5:1, large/bold text ≥ 3:1, visible focus
indicators on every interactive element, full keyboard navigation, correct semantic
landmarks and heading order, labelled form controls, and a `prefers-reduced-motion`
alternative for every animation. Full light and dark theme parity.
