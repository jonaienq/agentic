# Web on phones and touch

## Skills

- `mobile-native` for viewport, tap, scroll and safe-area fixes.
- `gestures` for drag, swipe and sheets. `interrupt-ui` for anything that opens and closes.
- `impeccable` with `reference/adapt.md` to restructure a desktop layout.

## Rules

- Restructure for the phone. Do not shrink the desktop.
- Touch targets at least 44px. Inputs at least 16px, so iOS does not zoom.
- Hover styles only inside `@media (hover: hover)`.
- `dvh` instead of `100vh`; `env(safe-area-inset-*)` around fixed bars.
- Every gesture has a tap alternative.
- Titles, amounts and actions stay readable at 320px.

## Verify

Capture 320, 390 and 430px wide with the harness in [web-product.md](web-product.md), plus landscape
and the keyboard-open state. Emulation does not show sticky hover, zoom on focus or real scroll feel:
list those as "needs a real device".
