# Prompt 5: VeriReason web app (professional, simple, not AI-looking)

Paste the block below into a session in `D:\veri_reason`.

> **Before using it:** ARCHITECTURE v1.2 plans a **Streamlit** ops dashboard for Step 9. A custom web app that replaces or adds to it is an **architecture change**, so it needs a change request first (architect → reviewer → Vishnu → DECISIONS.md). The prompt starts with that step.

```
Read CLAUDE.md, docs/STATE.md, docs/DECISIONS.md, docs/ENGINEERING_GUIDELINES.md,
docs/architecture/ARCHITECTURE.md (C-numbers, §8 service, §9 config, §10 privacy)
and docs/architecture/BUILD_PLAN.md (Steps 8 and 9).

GOAL
Build a small internal web app for a lender's operations / compliance staff that
shows how VeriReason decided and explained a loan rejection. It must look like a
real bank back-office tool made by a careful human team: professional, plain,
dense, calm. It must NOT look AI-generated.

PROCESS (do not skip)
1. Change request first. Have `architect` write docs/architecture/CR-03-web-app.md:
   - whether this web app replaces the Step 9 Streamlit dashboard or sits beside it;
   - pages, data sources, auth, dependencies, risks.
   Then `reviewer` reviews it. Then ask Vishnu to approve, and log it in
   DECISIONS.md. Recommended scope: it replaces Step 9 and reads from the
   Step 8 FastAPI service plus files under results/ and artifacts/.
2. Plan with agent-skills:planning-and-task-breakdown: about 5-7 tasks, each
   with acceptance criteria and a verify step.
3. Build one task at a time with `builder`. TDD for any logic. Follow the
   Karpathy rules (think first, simplest code, surgical changes, verify loops).
4. Review with `reviewer` (agent-skills:code-review-and-quality, five axes,
   mutation test, plus the design checklist below). Max 3 rounds.
5. Commit and push only after APPROVED.

STACK (keep it boring)
- FastAPI (already in the stack) serving server-rendered Jinja2 templates.
  jinja2 is a small new dependency: give a one-line reason and ask Vishnu.
- One hand-written CSS file. No Tailwind, no component library, no CSS framework.
- No JS framework. At most a few lines of vanilla JS (e.g. copy a letter).
  HTMX only if it removes real code, and give the reason.
- Password gate as in D-001 (env var VERIREASON_DASHBOARD_PASSWORD,
  hmac.compare_digest, fail closed if unset). Read-only. No secrets in pages.

PAGES (real data only, no invented numbers)
1. Applications: a table of rejected test applicants, showing letter_ref, PD,
   decision, number of stated reasons, writer, verdict (pass/fallback),
   created_at. Has a filter and paging. Never show SK_ID_CURR to providers;
   it may appear here only as an internal column if ARCHITECTURE §10 allows it.
2. Application detail:
   - decision and PD vs threshold;
   - each stated reason with its level (specific / coarse / generic) and
     stability (e.g. "95% of 40 models");
   - dropped-as-unstable reasons;
   - the final letter exactly as sent, and whether it came from the LLM or the
     template, with the verifier verdict per rule (R1-R8) and the reason for
     any fallback;
   - provenance: model tag, taxonomy version, verifier_version, hashes.
3. Model & stability: the headline numbers from results/ (test AUC with CI,
   reject share, U and U1 with CI at tau 0.8, the tau trade-off table, the
   multiplicity 27.2%). Every number shows its source file. A static PNG or
   one simple SVG chart is fine. No chart library unless needed.
4. Letters QA: per-writer counts, fallback rate, per-rule failure counts.
   Each one is labelled provisional or final, exactly as the step reports
   label it.
5. About: three plain paragraphs on what the system does and its limits (data
   is not Indian; SHAP is not causal; the stability set is a lower bound).
   Use PROJECT_BRIEF §4 wording. Say "aligned with" FREE-AI, never "required by".

AVOID: signs that a page is AI-generated (each one is a review finding)
Colour and effects
- Purple/indigo/violet gradients, gradient text, gradient borders, rainbow accents.
- Glassmorphism, frosted blur, glowing blobs, neon, "aurora" backgrounds, noise.
- Dark mode by default with glowing accents.
- Heavy drop shadows on every card; shadow + border + radius on everything.
Layout
- A big centred hero with a slogan ("Unlock the power of explainable AI").
- Three identical feature cards in a row, each with an icon on top.
- Bento grids, floating cards, everything centred, huge empty whitespace.
- The same rounded-2xl card wrapping every piece of content.
- Landing-page sections (pricing, testimonials, FAQ, CTA band) in an internal tool.
Type and copy
- Inter or the framework default font everywhere with no type scale.
- Emoji in headings, buttons or bullets; ✨ 🚀 🔥 sparkles; "magic" icons.
- Marketing words: seamless, effortless, powerful, unlock, leverage,
  revolutionise, supercharge, cutting-edge, "in seconds".
- Title Case On Every Label; exclamation marks; vague CTAs ("Get started").
- Placeholder or invented stats, fake testimonials, lorem ipsum, stock avatars.
Components and motion
- An icon next to every label; lucide/heroicons sprinkled for decoration.
- Pill badges everywhere ("New", "AI-powered", "Beta").
- Fade-in / slide-up on scroll, hover lifts, animated counters, shimmer skeletons.
- Default shadcn/Tailwind UI look; perfectly symmetric decorative spacing.

DO: look like a mature internal finance tool
- Left-aligned layout: a thin top bar (product name, environment tag, sign out)
  and a simple left nav. Max content width about 1200 px. Tables are the main
  element.
- Palette: near-white background (#fafaf9 or plain white), dark grey text
  (#1f2328), ONE muted accent (for example a deep blue #1d4ed8 or a bank green
  #166534) used only for links and the primary action. Status colours used
  sparingly: green pass, amber fallback, red error. Each one also has a text
  label, never colour alone.
- Type: a system font stack (or IBM Plex Sans + IBM Plex Mono, self-hosted).
  About 14-15 px body. Clear scale: 24/18/15/13. Tabular numerals for numbers.
  Monospace for refs and hashes.
- Borders (1px #d0d7de) instead of shadows. Radius 4-6 px. Dense rows with
  zebra striping or row dividers. Sticky table headers.
- Copy: short, specific, sentence case, the vocabulary of an operations team.
  For example: "Letter sent from template: rule R5 failed (unsupported
  number)". Units always shown (%, models, ms).
- Real states: empty ("No letters for this filter"), loading, and error, each
  with a specific message. No spinners longer than needed.
- Accessibility: WCAG AA contrast, visible focus rings, keyboard navigation,
  proper table markup (<th scope>), labels on inputs, no meaning by colour alone.
- Print-friendly letter view (a compliance officer may print it).
- Every number links to, or names, its source file and run.

DESIGN REVIEW CHECKLIST (the reviewer fills this in)
- [ ] None of the AVOID items appear (list any found, with file:line).
- [ ] One accent colour; the status colours carry text labels.
- [ ] No shadows except focus rings; radius ≤ 6 px.
- [ ] No emoji, no decorative icons, no marketing words (grep the templates).
- [ ] Every displayed metric comes from results/ or artifacts/, with its source shown.
- [ ] Contrast AA checked; keyboard-only walkthrough works.
- [ ] Screenshots of every page, at 1280 px and 1440 px, are in the report.

WORKSPACE (what the app reads; never writes)
- configs/default.yaml, taxonomy.yaml, verifier_aliases.yaml, letter_template.yaml
- artifacts/CURRENT.json: pointers to the current reasons, gated reasons, letters
- artifacts/reasons/<reasons_gated>/reasons.jsonl: stated / dropped reasons, provenance
- artifacts/letters/{groq,gemini}/p1-reasons-gated-v1-a4bde47/letters.jsonl
- artifacts/letters/letter_refs.parquet, partitions.parquet
- results/model/baseline.json, tuning.csv: AUC with CI, threshold, default rates
- results/stability/summary.json, tau_tradeoff.csv/.png, family_instability.csv
- results/audit/proxy_audit.csv, unsayable.json; results/reasons/family_top1.csv
- results/eval/template_invariant.json and verdicts-<version>.jsonl
- Code to reuse (do not duplicate): verireason/service/schemas.py,
  verireason/verifier/verify.py, verireason/writer/pipeline.py, verireason/config.py
- New code goes in: verireason/web/ (app, templates/, static/app.css), tests/test_web_*.py

PROJECT STEPS (context for the About page and for scoping)
0 Setup: done
1 Data and baseline model: done on real data (test AUC 0.7777 [0.7702, 0.7856])
2 Taxonomy and lawful-reason audit: done (Vishnu's sign-off pending)
3 Reason engine: done (65.6% of top-1 reasons are the opaque external score)
4 Stability study and gate: done (40 models; U 0.3685 [0.3538, 0.3773] at tau 0.8;
  27.2% of rejected applicants would be approved by at least one model)
5 Letter writer and template: done (Groq gpt-oss-120b, Gemini 3.5 Flash; 200 letters per writer, D-010)
6 Verifier: done (MiniCheck run pending on Colab)
7 Evaluation: next
8 Service (FastAPI + audit log): planned; this web app depends on it
9 Ops dashboard: replaced by this web app if CR-03 is approved
10 Write-up and demo
Check docs/STATE.md and docs/PROGRESS.md for the current numbers before you
show any of them. Never invent numbers.

DONE WHEN
- CR-03 approved and logged; all tasks APPROVED by reviewer.
- pytest -q and ruff are clean; tests cover auth (no password → 401 or redirect,
  fail closed), each page renders with fixture data, and no page leaks a key.
- Screenshots in docs/steps/step-web-report.md; the design checklist all ticked.
```
