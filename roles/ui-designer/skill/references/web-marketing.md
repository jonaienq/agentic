# Landing pages, marketing sites and portfolios

The visitor decides in seconds. Commit to one idea that only this product could use.

## Skills

- New page: `design-taste-frontend` for direction, starting files and its browser check.
- Existing page: `impeccable` with `polish`, `critique`, `bolder` or `quieter`.
- Copy: `taste-copywriting`. Motion: `emil-design-eng`, then `animate`.
- Final gate: `anti-ui-slop`.

## Rules

- The offer and next step are clear in three seconds.
- For technical products the hero is the product working: real CLI output, config or UI.
- Choose light or dark from the scene it is used in, not the category.
- Display text at most 6rem, tracking no tighter than -0.04em. `text-wrap: balance` on headings,
  `pretty` on prose.
- Vary scale and density down the page. Do not add cards to create rhythm.
- Terminal or demo animations: first line within 250ms, about 5s in total, static end state under
  reduced motion.
- Every claim comes from supplied facts.

## Assets

- Transparent logos and icons: `gpt-image-1` with `background: "transparent"`. `gpt-image-2` has no
  alpha; use it for opaque banners.
- Shrink small marks: `sips -Z 256 logo.png --out icon.png`.

## Verify

Same harness and sizes as [web-product.md](web-product.md), plus 1920px wide. Wait for fonts and
animations before capture. Horizontal scroll usually comes from a full-bleed element with negative
insets; fix it, then use `overflow-x: clip` (`hidden` breaks sticky). After an approved deploy, capture
the live URL too.
