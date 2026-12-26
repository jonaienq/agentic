# Desktop apps

## Skills

| Stack | Skills |
|---|---|
| macOS, SwiftUI or AppKit | `macos-design-guidelines`, `swiftui-expert-skill`; `swiftui-liquid-glass` on macOS 26+ |
| Electron, Tauri | [web-product.md](web-product.md) and its skills, plus `macos-design-guidelines` for menus and shortcuts |
| Physical motion, materials, springs | `apple-design` |

## Rules

- Every action has a menu item or shortcut. Standard shortcuts keep their meaning.
- Windows resize freely: check the minimum size, a half screen and full screen.
- Density suits a pointer: rows of 24 to 32pt are fine.
- Respect system accent, appearance, contrast and reduced motion settings.
- Show inactive-window, hover and drag states.

## Verify

Use the app's own capture command or a SwiftUI preview snapshot first. `screencapture -l <window-id>`
needs screen-recording permission. If capture is not possible, ask for a screenshot in `/tmp` and mark
the work unverified until you have read it.
