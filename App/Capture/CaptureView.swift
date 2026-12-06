import AVKit
import SwiftUI
import UIKit
import UniformTypeIdentifiers

struct CaptureView: View {
    @Bindable var editorViewModel: EditorViewModel
    let onClose: () -> Void
    let onCaptured: @MainActor @Sendable (Data, UTType) -> Void

    @State private var viewModel = CaptureViewModel()
    @Environment(\.openURL) private var openURL
    @Environment(\.scenePhase) private var scenePhase

    private var framingGuide: FramingGuideSpec {
        FramingGuideSpec.make(
            selectedLens: editorViewModel.defaultSessionLens,
            hasBootstrappedLenses: editorViewModel.availableLenses.contains(where: { !$0.isBypass }),
            displayZoom: viewModel.currentDisplayZoom
        )
    }

    var body: some View {
        ZStack {
            GlassworkTheme.background
                .ignoresSafeArea()

            VStack(spacing: 0) {
                topBar
                    .opacity(viewModel.isSystemControlsFullscreen ? 0.0 : 1.0)
                    .animation(.easeInOut(duration: 0.18), value: viewModel.isSystemControlsFullscreen)

                viewfinderStage

                bottomControlDeck
                    .opacity(viewModel.isSystemControlsFullscreen ? 0.0 : 1.0)
                    .animation(.easeInOut(duration: 0.18), value: viewModel.isSystemControlsFullscreen)
            }

            if let error = viewModel.captureErrorMessage {
                errorBanner(error)
            }
        }
        .preferredColorScheme(.dark)
        .onCameraCaptureEvent(isEnabled: viewModel.state == .running) { event in
            if event.phase == .ended {
                viewModel.capturePhoto(onCaptured: onCaptured)
            }
        }
        .task {
            await editorViewModel.releaseEditorResourcesBeforeCapture()
            guard !Task.isCancelled else { return }
            await viewModel.start(isBackgrounded: scenePhase == .background)
        }
        .onChange(of: scenePhase) { _, newPhase in
            switch newPhase {
            case .active:
                Task { await viewModel.handleSceneActive() }
            case .background:
                Task { await viewModel.handleSceneBackgrounded() }
            default:
                break
            }
        }
        .onDisappear {
            viewModel.invalidateForDismissal()
            Task { await viewModel.shutdown() }
        }
    }

    // MARK: - Top Bar

    private var topBar: some View {
        HStack(alignment: .center) {
            Button("Close") {
                viewModel.invalidateForDismissal()
                Task {
                    await viewModel.shutdown()
                    onClose()
                }
            }
            .font(.system(size: 15, weight: .regular))
            .foregroundStyle(GlassworkTheme.textSecondary)
            .frame(minWidth: 64, alignment: .leading)

            Spacer()

            VStack(spacing: 2) {
                Text(framingGuide.lensLabel)
                    .font(.system(size: 13, weight: .semibold, design: .monospaced))
                    .tracking(1.0)
                    .foregroundStyle(GlassworkTheme.textPrimary)
                    .lineLimit(1)

                Text(String(format: "%.0fMM NATIVE", framingGuide.nativeFocalLengthMM.rounded()))
                    .font(.system(size: 9, weight: .medium, design: .monospaced))
                    .tracking(1.4)
                    .foregroundStyle(GlassworkTheme.textTertiary)
                    .lineLimit(1)
            }

            Spacer()

            formatBadgeView
                .frame(minWidth: 64, alignment: .trailing)
        }
        .padding(.horizontal, 16)
        .padding(.top, 8)
        .padding(.bottom, 10)
        .background(GlassworkTheme.background)
    }

    private var formatBadgeView: some View {
        Text(viewModel.formatBadge.rawValue)
            .font(.system(size: 9, weight: .semibold, design: .monospaced))
            .tracking(0.9)
            .foregroundStyle(
                viewModel.formatBadge == .proRAW12MP
                    ? GlassworkTheme.accent
                    : GlassworkTheme.textSecondary
            )
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background(GlassworkTheme.surfaceElevated, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .strokeBorder(
                        viewModel.formatBadge == .proRAW12MP
                            ? GlassworkTheme.accent.opacity(0.45)
                            : GlassworkTheme.border,
                        lineWidth: 0.75
                    )
            )
            .lineLimit(1)
            .fixedSize()
    }

    // MARK: - Viewfinder Stage

    private var viewfinderStage: some View {
        ZStack {
            GlassworkTheme.background

            switch viewModel.state {
            case .running, .starting:
                livePreviewFrame
            case .checkingPermission:
                statusCard(
                    icon: "camera.aperture",
                    title: "CAMERA ACCESS",
                    message: "Requesting permission to use the camera."
                )
            case .unavailable:
                statusCard(
                    icon: "video.slash",
                    title: "CAMERA UNAVAILABLE",
                    message: "Camera unavailable on this device"
                )
            case .permissionDenied:
                permissionDeniedCard
            case .failed(let message):
                failedCard(message)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var livePreviewFrame: some View {
        ZStack {
            CameraPreviewView(previewSource: viewModel.previewSource)
                .aspectRatio(3.0 / 4.0, contentMode: .fit)
                .clipped()
                .overlay {
                    framingGuideOverlay
                }
                .overlay {
                    if viewModel.shutterFlashActive {
                        Color.black.opacity(0.7)
                    }
                }
                .overlay(alignment: .top) {
                    if let note = viewModel.pressureNote {
                        thermalNotePill(note)
                            .padding(.top, 12)
                    }
                }
                .overlay {
                    if case .interrupted(let reason) = viewModel.interruption {
                        interruptionOverlay(reason)
                    }
                }
                .overlay {
                    if viewModel.state == .starting {
                        ProgressView()
                            .tint(GlassworkTheme.accent)
                    }
                }
                .clipShape(RoundedRectangle(cornerRadius: 4, style: .continuous))
        }
    }

    @ViewBuilder
    private var framingGuideOverlay: some View {
        if let scale = framingGuide.scale {
            GeometryReader { proxy in
                let boxW = proxy.size.width * scale
                let boxH = proxy.size.height * scale
                let originX = (proxy.size.width - boxW) * 0.5
                let originY = (proxy.size.height - boxH) * 0.5
                let frameRect = CGRect(x: originX, y: originY, width: boxW, height: boxH)

                ZStack(alignment: .topLeading) {
                    Canvas { context, size in
                        // Subtle dim outside the Equiv. Mag virtual lens framing area.
                        var outer = Path(CGRect(origin: .zero, size: size))
                        outer.addRect(frameRect)
                        context.fill(
                            outer,
                            with: .color(Color.black.opacity(0.32)),
                            style: FillStyle(eoFill: true)
                        )

                        // Crisp viewfinder frame line.
                        context.stroke(
                            Path(frameRect),
                            with: .color(GlassworkTheme.textPrimary.opacity(0.65)),
                            lineWidth: 0.75
                        )

                        // Rangefinder-style corner ticks in accent colour.
                        let tick = min(14.0, min(boxW, boxH) * 0.16)
                        var corners = Path()
                        // Top-left
                        corners.move(to: CGPoint(x: frameRect.minX, y: frameRect.minY + tick))
                        corners.addLine(to: CGPoint(x: frameRect.minX, y: frameRect.minY))
                        corners.addLine(to: CGPoint(x: frameRect.minX + tick, y: frameRect.minY))
                        // Top-right
                        corners.move(to: CGPoint(x: frameRect.maxX - tick, y: frameRect.minY))
                        corners.addLine(to: CGPoint(x: frameRect.maxX, y: frameRect.minY))
                        corners.addLine(to: CGPoint(x: frameRect.maxX, y: frameRect.minY + tick))
                        // Bottom-left
                        corners.move(to: CGPoint(x: frameRect.minX, y: frameRect.maxY - tick))
                        corners.addLine(to: CGPoint(x: frameRect.minX, y: frameRect.maxY))
                        corners.addLine(to: CGPoint(x: frameRect.minX + tick, y: frameRect.maxY))
                        // Bottom-right
                        corners.move(to: CGPoint(x: frameRect.maxX - tick, y: frameRect.maxY))
                        corners.addLine(to: CGPoint(x: frameRect.maxX, y: frameRect.maxY))
                        corners.addLine(to: CGPoint(x: frameRect.maxX, y: frameRect.maxY - tick))

                        context.stroke(
                            corners,
                            with: .color(GlassworkTheme.accent),
                            lineWidth: 1.5
                        )
                    }

                    Text(framingGuide.lensLabel)
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .tracking(1.1)
                        .foregroundStyle(GlassworkTheme.textPrimary)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(Color.black.opacity(0.68), in: RoundedRectangle(cornerRadius: 4, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 4, style: .continuous)
                                .strokeBorder(GlassworkTheme.accent.opacity(0.7), lineWidth: 0.75)
                        )
                        .offset(x: frameRect.minX + 6, y: frameRect.minY + 6)
                }
            }
            .allowsHitTesting(false)
        }
    }

    private func thermalNotePill(_ note: String) -> some View {
        HStack(spacing: 6) {
            Image(systemName: "thermometer.high")
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(GlassworkTheme.accent)
            Text(note)
                .font(.system(size: 10, weight: .semibold, design: .monospaced))
                .tracking(0.9)
                .foregroundStyle(GlassworkTheme.textPrimary)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(Color.black.opacity(0.75), in: Capsule())
        .overlay(
            Capsule()
                .strokeBorder(GlassworkTheme.accent.opacity(0.65), lineWidth: 0.75)
        )
        .allowsHitTesting(false)
    }

    private func interruptionOverlay(_ reason: String) -> some View {
        ZStack {
            Color.black.opacity(0.72)
            VStack(spacing: 8) {
                Image(systemName: "pause.circle")
                    .font(.system(size: 28, weight: .medium))
                    .foregroundStyle(GlassworkTheme.accent)
                Text(reason)
                    .font(.system(size: 12, weight: .medium, design: .monospaced))
                    .foregroundStyle(GlassworkTheme.textPrimary)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 24)
            }
        }
    }

    private func statusCard(icon: String, title: String, message: String) -> some View {
        VStack(spacing: 14) {
            Image(systemName: icon)
                .font(.system(size: 30, weight: .medium))
                .foregroundStyle(GlassworkTheme.textSecondary)

            Text(title)
                .font(.system(size: 12, weight: .semibold, design: .monospaced))
                .tracking(1.6)
                .foregroundStyle(GlassworkTheme.textPrimary)

            Text(message)
                .font(.system(size: 14, weight: .regular))
                .foregroundStyle(GlassworkTheme.textSecondary)
                .multilineTextAlignment(.center)
        }
        .padding(.horizontal, 28)
        .padding(.vertical, 24)
        .background(GlassworkTheme.surface, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .strokeBorder(GlassworkTheme.border, lineWidth: 1)
        )
        .padding(.horizontal, 28)
    }

    private var permissionDeniedCard: some View {
        VStack(spacing: 16) {
            Image(systemName: "camera.badge.ellipsis")
                .font(.system(size: 30, weight: .medium))
                .foregroundStyle(GlassworkTheme.accent)

            Text("CAMERA ACCESS REQUIRED")
                .font(.system(size: 12, weight: .semibold, design: .monospaced))
                .tracking(1.5)
                .foregroundStyle(GlassworkTheme.textPrimary)

            Text("Glasswork needs camera permission to shoot photos for full-frame lens emulation.")
                .font(.system(size: 14, weight: .regular))
                .foregroundStyle(GlassworkTheme.textSecondary)
                .multilineTextAlignment(.center)

            Button {
                if let url = URL(string: UIApplication.openSettingsURLString) {
                    openURL(url)
                }
            } label: {
                Text("Open Settings")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(Color.black)
                    .padding(.horizontal, 20)
                    .padding(.vertical, 10)
                    .background(GlassworkTheme.accent, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 28)
        .padding(.vertical, 24)
        .background(GlassworkTheme.surface, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .strokeBorder(GlassworkTheme.border, lineWidth: 1)
        )
        .padding(.horizontal, 28)
    }

    private func failedCard(_ message: String) -> some View {
        VStack(spacing: 16) {
            Image(systemName: "exclamationmark.triangle")
                .font(.system(size: 28, weight: .medium))
                .foregroundStyle(GlassworkTheme.accent)

            Text("CAMERA ERROR")
                .font(.system(size: 12, weight: .semibold, design: .monospaced))
                .tracking(1.5)
                .foregroundStyle(GlassworkTheme.textPrimary)

            Text(message)
                .font(.system(size: 13, weight: .regular))
                .foregroundStyle(GlassworkTheme.textSecondary)
                .multilineTextAlignment(.center)

            Button {
                Task { await viewModel.start(isBackgrounded: scenePhase == .background) }
            } label: {
                Text("Retry")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(Color.black)
                    .padding(.horizontal, 20)
                    .padding(.vertical, 10)
                    .background(GlassworkTheme.accent, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 28)
        .padding(.vertical, 24)
        .background(GlassworkTheme.surface, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .strokeBorder(GlassworkTheme.border, lineWidth: 1)
        )
        .padding(.horizontal, 28)
    }

    // MARK: - Bottom Control Deck (Lens Chips + Shutter)

    private var bottomControlDeck: some View {
        VStack(spacing: 20) {
            lensChipRow
            shutterButton
        }
        .frame(maxWidth: .infinity)
        .padding(.top, 16)
        .padding(.bottom, 26)
        .background(GlassworkTheme.surface)
        .overlay(alignment: .top) {
            Rectangle()
                .fill(GlassworkTheme.border)
                .frame(height: 0.75)
        }
    }

    private var lensChipRow: some View {
        HStack(spacing: 10) {
            ForEach(viewModel.lensSteps) { step in
                let isSelected = (viewModel.activeLensStepID == step.id)
                Button {
                    viewModel.selectLensStep(step)
                } label: {
                    Text(step.label)
                        .font(.system(size: 12, weight: .semibold, design: .monospaced))
                        .foregroundStyle(
                            isSelected
                                ? Color.black
                                : (viewModel.state == .running ? GlassworkTheme.textPrimary : GlassworkTheme.textTertiary)
                        )
                        .frame(minWidth: 46)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 7)
                        .background(
                            isSelected ? GlassworkTheme.accent : GlassworkTheme.surfaceElevated,
                            in: Capsule()
                        )
                        .overlay(
                            Capsule()
                                .strokeBorder(
                                    isSelected ? GlassworkTheme.accent : GlassworkTheme.border,
                                    lineWidth: 1
                                )
                        )
                }
                .buttonStyle(.plain)
                .disabled(viewModel.state != .running || viewModel.isCapturing)
            }
        }
    }

    private var shutterButton: some View {
        Button {
            viewModel.capturePhoto(onCaptured: onCaptured)
        } label: {
            ZStack {
                Circle()
                    .strokeBorder(
                        viewModel.canShoot ? GlassworkTheme.textPrimary : GlassworkTheme.textTertiary,
                        lineWidth: 3.5
                    )
                    .frame(width: 76, height: 76)

                if viewModel.isCapturing {
                    Circle()
                        .fill(GlassworkTheme.accent.opacity(0.22))
                        .frame(width: 62, height: 62)
                    ProgressView()
                        .tint(GlassworkTheme.accent)
                } else {
                    Circle()
                        .fill(viewModel.canShoot ? GlassworkTheme.textPrimary : GlassworkTheme.surfaceElevated)
                        .frame(width: 62, height: 62)
                }
            }
        }
        .buttonStyle(.plain)
        .disabled(!viewModel.canShoot)
        .accessibilityLabel("Shutter")
    }

    private func errorBanner(_ message: String) -> some View {
        VStack {
            HStack(spacing: 8) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .foregroundStyle(Color.white)
                Text(message)
                    .font(.system(size: 12, weight: .medium, design: .monospaced))
                    .foregroundStyle(Color.white)
                    .lineLimit(3)
                Spacer()
                Button {
                    viewModel.captureErrorMessage = nil
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundStyle(Color.white.opacity(0.85))
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
            .background(Color.red.opacity(0.9), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            .padding(.horizontal, 16)
            .padding(.top, 56)

            Spacer()
        }
    }
}
