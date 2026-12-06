import SwiftUI

enum GlassworkTheme {
    static let background = Color(red: 0.035, green: 0.035, blue: 0.043)       // #09090B
    static let surface = Color(red: 0.078, green: 0.078, blue: 0.094)          // #141418
    static let surfaceElevated = Color(red: 0.114, green: 0.114, blue: 0.133)  // #1D1D22
    static let border = Color(red: 0.165, green: 0.165, blue: 0.192)           // #2A2A31
    static let textPrimary = Color(red: 0.957, green: 0.957, blue: 0.965)      // #F4F4F6
    static let textSecondary = Color(red: 0.580, green: 0.580, blue: 0.620)    // #94949E
    static let textTertiary = Color(red: 0.392, green: 0.392, blue: 0.431)     // #64646E
    static let accent = Color(red: 1.0, green: 0.416, blue: 0.102)             // #FF6A1A
    static let accentTint = Color(red: 1.0, green: 0.416, blue: 0.102).opacity(0.14)
    static let statusGreen = Color(red: 0.188, green: 0.820, blue: 0.345)      // #30D158
}

/// Precision vector aperture mark for the start screen.
struct ApertureMarkView: View {
    let size: CGFloat

    var body: some View {
        Canvas { context, canvasSize in
            let cx = canvasSize.width * 0.5
            let cy = canvasSize.height * 0.5
            let rOuter = min(cx, cy) * 0.92
            let rInner = rOuter * 0.39

            // Outer lens barrel ring
            let outerRect = CGRect(x: cx - rOuter, y: cy - rOuter, width: rOuter * 2, height: rOuter * 2)
            context.stroke(
                Path(ellipseIn: outerRect),
                with: .color(GlassworkTheme.textSecondary.opacity(0.5)),
                lineWidth: 1.5
            )

            // 7 aperture blade lines tangent to inner heptagon
            let n = 7
            let verts: [CGPoint] = (0..<n).map { i in
                let a = (2.0 * .pi * Double(i)) / Double(n) - .pi / 2.0
                return CGPoint(x: cx + rInner * cos(a), y: cy + rInner * sin(a))
            }

            let clipPath = Path(ellipseIn: outerRect.insetBy(dx: 3, dy: 3))
            context.clip(to: clipPath)

            for i in 0..<n {
                let p0 = verts[i]
                let p1 = verts[(i + 1) % n]
                let dx = p1.x - p0.x
                let dy = p1.y - p0.y
                let len = hypot(dx, dy)
                guard len > 0 else { continue }
                let ux = dx / len
                let uy = dy / len
                let far = CGPoint(x: p0.x + ux * rOuter * 2.2, y: p0.y + uy * rOuter * 2.2)

                var line = Path()
                line.move(to: p0)
                line.addLine(to: far)
                context.stroke(line, with: .color(GlassworkTheme.textPrimary.opacity(0.85)), lineWidth: 1.4)
            }

            // Inner warm optical accent ring
            let accentR = rInner * 0.45
            let accentRect = CGRect(x: cx - accentR, y: cy - accentR, width: accentR * 2, height: accentR * 2)
            context.stroke(
                Path(ellipseIn: accentRect),
                with: .color(GlassworkTheme.accent.opacity(0.9)),
                lineWidth: 1.25
            )
        }
        .frame(width: size, height: size)
    }
}

/// Shared floating toast pill displayed above StartView and EditorView.
struct GlassworkToastView: View {
    let message: String

    var body: some View {
        VStack {
            HStack(spacing: 8) {
                Image(systemName: "checkmark.circle.fill")
                    .foregroundStyle(GlassworkTheme.statusGreen)
                Text(message)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(GlassworkTheme.textPrimary)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 10)
            .background(GlassworkTheme.surfaceElevated, in: Capsule())
            .overlay(
                Capsule()
                    .strokeBorder(GlassworkTheme.border, lineWidth: 1)
            )
            .shadow(color: Color.black.opacity(0.5), radius: 10, y: 4)
            .padding(.top, 56)

            Spacer()
        }
        .allowsHitTesting(false)
        .transition(.opacity)
    }
}
