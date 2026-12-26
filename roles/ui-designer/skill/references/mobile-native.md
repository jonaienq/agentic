# iOS, iPadOS, Android and React Native

Platform conventions outrank house style.

## Skills

| Stack | Skills |
|---|---|
| iOS, SwiftUI | `ios-design-guidelines`, `swiftui-expert-skill`, `swiftui-animation`; `swiftui-liquid-glass` on iOS 26+ |
| Android, Compose | `android-design-guidelines` |
| React Native, Expo | `animate-expo`, plus the guidelines of each target platform |
| Any | `impeccable` with `reference/adapt.native.md`, and `reference/ios.md` or `reference/android.md` |
| Janky SwiftUI | `swiftui-performance-audit` |

## Rules

- System navigation, sheets, back behavior and type styles before custom ones.
- Targets at least 44pt on iOS and 48dp on Android.
- Support Dynamic Type or font scale, dark mode, VoiceOver or TalkBack, and reduced motion.
- Respect safe areas, the Dynamic Island and edge-to-edge insets.

## Verify

- iOS: `xcrun simctl io booted screenshot /tmp/ios.png`
- Android: `adb exec-out screencap -p > /tmp/android.png`

Capture the smallest and largest supported device, light and dark, and the largest text size. Gesture
feel and haptics need a real device; say so.
