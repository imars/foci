# Tuning forks — Template Voice

**Not injected into prompts. Embedded and used post-draft for voice
checking.** Anything here will be detected if the writer reproduces
it.

Write 2–5 exemplar passages that demonstrate the voice at pitch.
Each should be 2–4 sentences. The pipeline parses sections of the
form:

    ## <Content type> — *<title>* [optional "(reference only)"]

    > body line 1
    > body line 2
    > …

Content types the parser recognises: `dispatch`, `op-ed`,
`editorial`, `showcase`.

---

## Dispatch — *(example dispatch title)*

> Replace this blockquote with 2–4 sentences of prose in this
> voice's register for a news-dispatch context.

## Showcase blurb — *(example showcase title)*

> Replace this blockquote with 2–4 sentences of prose in this voice's
> register for a personal-project showcase context.

## Op-ed opening — *(example op-ed title)*

> Replace this blockquote with 2–4 sentences of prose in this voice's
> register for an op-ed / long-form argument context. Just the
> opening paragraph is enough — the pipeline uses it to calibrate
> register, not to clone the full piece.
