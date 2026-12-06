import GlassworkCore
import SwiftUI

struct EditorView: View {
    @Bindable var viewModel: EditorViewModel

    var body: some View {
        ZStack {
            GlassworkTheme.background
                .ignoresSafeArea()

            VStack(spacing: 0) {
                topBar
                imageStage
                underImageBar
                controlsPanel
            }

            if viewModel.isLoadingPhoto {
                loadingOverlay
            }

            if viewModel.isExporting {
                exportProgressOverlay
            }

            if viewModel.isSavingDraft {
                savingDraftOverlay
            }

            if let error = viewModel.errorMessage, !viewModel.isLoadingPhoto {
                errorBanner(error)
            }
        }
    }

    // MARK: - Top Bar

    private var topBar: some View {
        HStack(alignment: .center) {
            Button("Cancel") {
                viewModel.cancelEditor()
            }
            .font(.system(size: 15, weight: .regular))
            .foregroundStyle(viewModel.isSavingOrExporting ? GlassworkTheme.textSecondary.opacity(0.4) : GlassworkTheme.textSecondary)
            .disabled(viewModel.isSavingOrExporting)
            .accessibilityHidden(viewModel.isSavingOrExporting)
            .frame(minWidth: 64, alignment: .leading)

            Spacer()

            VStack(spacing: 2) {
                Text(viewModel.selectedLens.headerTitle(stop: viewModel.selectedStop))
                    .font(.system(size: 14, weight: .semibold, design: .monospaced))
                    .tracking(1.0)
                    .foregroundStyle(GlassworkTheme.textPrimary)
                    .lineLimit(1)

                Text(viewModel.editorSubtitle)
                    .font(.system(size: 9, weight: .medium, design: .monospaced))
                    .tracking(1.5)
                    .foregroundStyle(GlassworkTheme.textTertiary)
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
            }

            Spacer()

            Button("Done") {
                viewModel.saveDraftAndClose()
            }
            .font(.system(size: 15, weight: .semibold))
            .foregroundStyle(viewModel.canSave ? GlassworkTheme.accent : GlassworkTheme.accent.opacity(0.4))
            .disabled(!viewModel.canSave)
            .frame(minWidth: 64, alignment: .trailing)
        }
        .padding(.horizontal, 16)
        .padding(.top, 8)
        .padding(.bottom, 10)
        .background(GlassworkTheme.background)
    }

    // MARK: - Image Viewport + Telemetry Pill + Focus Reticle

    private var imageStage: some View {
        GeometryReader { proxy in
            let containerSize = proxy.size
            let imgSize: CGSize = {
                if let meta = viewModel.metadata {
                    return CGSize(width: meta.previewWidth, height: meta.previewHeight)
                }
                return containerSize
            }()
            let fitted = aspectFitRect(imageSize: imgSize, in: containerSize)

            ZStack(alignment: .topLeading) {
                MetalImageView(
                    imageTexture: viewModel.displayedTexture,
                    depthTexture: viewModel.depthTexture,
                    showDepthView: viewModel.showDepthView,
                    focusDistanceMeters: viewModel.focusDistanceMeters,
                    isDisplayLinear: viewModel.displayedTextureIsDisplayLinear,
                    onDisplayError: { viewModel.errorMessage = $0; viewModel.displayFailed = true },
                    showsRenderedResult: !viewModel.isComparingOriginal && viewModel.renderedTexture != nil,
                    onDisplayRecovered: {
                        guard viewModel.displayFailed else { return }
                        viewModel.displayFailed = false
                        if viewModel.errorMessage?.hasPrefix("Preview display failed") == true { viewModel.errorMessage = nil }
                    }
                )
                .frame(width: containerSize.width, height: containerSize.height)

                // Focus reticle mapped into exact fitted image coordinates
                if viewModel.originalTexture != nil && fitted.width > 0 && fitted.height > 0 {
                    let rx = fitted.minX + viewModel.focusPoint.x * fitted.width
                    let ry = fitted.minY + viewModel.focusPoint.y * fitted.height
                    focusReticle
                        .position(x: rx, y: ry)
                        .allowsHitTesting(false)
                }

                // Telemetry pill overlaid over the image
                if viewModel.metadata != nil {
                    HStack(spacing: 6) {
                        Circle()
                            .fill(GlassworkTheme.statusGreen)
                            .frame(width: 6, height: 6)
                        Text(viewModel.telemetryPillText)
                            .font(.system(size: 11, weight: .medium, design: .monospaced))
                            .foregroundStyle(GlassworkTheme.textPrimary)
                        if viewModel.isComparingOriginal {
                            Text("ORIG")
                                .font(.system(size: 9, weight: .bold, design: .monospaced))
                                .foregroundStyle(GlassworkTheme.accent)
                                .padding(.leading, 2)
                        }
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(Color.black.opacity(0.68), in: Capsule())
                    .overlay(
                        Capsule()
                            .strokeBorder(GlassworkTheme.border.opacity(0.9), lineWidth: 0.75)
                    )
                    .padding(.top, 10)
                    .frame(maxWidth: .infinity, alignment: .center)
                    .allowsHitTesting(false)
                }
            }
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in
                        guard fitted.width > 1, fitted.height > 1 else { return }
                        let nx = (value.location.x - fitted.minX) / fitted.width
                        let ny = (value.location.y - fitted.minY) / fitted.height
                        viewModel.updateFocus(normalizedPoint: CGPoint(x: nx, y: ny))
                    }
            )
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(GlassworkTheme.background)
    }

    private var focusReticle: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 3, style: .continuous)
                .strokeBorder(GlassworkTheme.accent, lineWidth: 1.5)
                .frame(width: 28, height: 28)
                .shadow(color: Color.black.opacity(0.65), radius: 2, x: 0, y: 1)

            Circle()
                .fill(GlassworkTheme.accent)
                .frame(width: 4, height: 4)
        }
    }

    // MARK: - Under Image Action Strip (Hold-to-Compare Eye + Depth View Toggle)

    private var underImageBar: some View {
        HStack(spacing: 12) {
            // Eye button: press and hold to compare original
            HStack(spacing: 6) {
                Image(systemName: viewModel.isComparingOriginal ? "eye.fill" : "eye")
                    .font(.system(size: 13, weight: .medium))
                Text("ORIG")
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .tracking(0.8)
            }
            .foregroundStyle(viewModel.isComparingOriginal ? GlassworkTheme.accent : GlassworkTheme.textSecondary)
            .padding(.horizontal, 12)
            .padding(.vertical, 7)
            .background(
                (viewModel.isComparingOriginal ? GlassworkTheme.accentTint : GlassworkTheme.surface),
                in: Capsule()
            )
            .overlay(
                Capsule()
                    .strokeBorder(
                        viewModel.isComparingOriginal ? GlassworkTheme.accent : GlassworkTheme.border,
                        lineWidth: 1
                    )
            )
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { _ in
                        if !viewModel.isComparingOriginal {
                            viewModel.isComparingOriginal = true
                        }
                    }
                    .onEnded { _ in
                        viewModel.isComparingOriginal = false
                    }
            )

            // Depth view toggle (Turbo colormap)
            Button {
                viewModel.showDepthView.toggle()
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "square.3.layers.3d")
                        .font(.system(size: 13, weight: .medium))
                    Text("DEPTH")
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .tracking(0.8)
                }
                .foregroundStyle(viewModel.showDepthView ? GlassworkTheme.accent : GlassworkTheme.textSecondary)
                .padding(.horizontal, 12)
                .padding(.vertical, 7)
                .background(
                    (viewModel.showDepthView ? GlassworkTheme.accentTint : GlassworkTheme.surface),
                    in: Capsule()
                )
                .overlay(
                    Capsule()
                        .strokeBorder(
                            viewModel.showDepthView ? GlassworkTheme.accent : GlassworkTheme.border,
                            lineWidth: 1
                        )
                )
            }
            .buttonStyle(.plain)
        }
        .padding(.vertical, 10)
    }

    // MARK: - Camera-Tool Controls Drawer

    private var controlsPanel: some View {
        VStack(spacing: 12) {
            lensSection
            colorSection
            apertureSection
            distanceMappingSection
            footerBar
            exportActionButton
        }
        .padding(.top, 12)
        .padding(.bottom, 10)
        .background(GlassworkTheme.surface)
        .overlay(alignment: .top) {
            Rectangle()
                .fill(GlassworkTheme.border)
                .frame(height: 0.75)
        }
    }

    // MARK: LENS Section

    private var lensSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("LENS")
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .tracking(1.4)
                    .foregroundStyle(GlassworkTheme.textSecondary)

                Spacer()

                if let meta = viewModel.metadata {
                    Text(meta.nativeLensCaption)
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundStyle(GlassworkTheme.textTertiary)
                }
            }
            .padding(.horizontal, 16)

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(viewModel.availableLenses) { lens in
                        lensCard(lens)
                    }
                }
                .padding(.horizontal, 16)
            }
        }
    }

    private func lensCard(_ lens: LensOption) -> some View {
        let isSelected = (lens.id == viewModel.selectedLensID)
        return Button {
            viewModel.selectLens(lens)
        } label: {
            VStack(alignment: .leading, spacing: 3) {
                Text(lens.makerLine)
                    .font(.system(size: 9, weight: .semibold, design: .monospaced))
                    .tracking(1.2)
                    .foregroundStyle(isSelected ? GlassworkTheme.accent : GlassworkTheme.textTertiary)

                Text(lens.modelLine)
                    .font(.system(size: 13, weight: .bold, design: .monospaced))
                    .tracking(0.5)
                    .foregroundStyle(GlassworkTheme.textPrimary)

                Text(lens.detailLine)
                    .font(.system(size: 9, weight: .medium, design: .monospaced))
                    .tracking(0.8)
                    .foregroundStyle(GlassworkTheme.textSecondary)
            }
            .frame(minWidth: 94, alignment: .leading)
            .padding(.horizontal, 11)
            .padding(.vertical, 9)
            .background(
                isSelected ? GlassworkTheme.accentTint : GlassworkTheme.surfaceElevated,
                in: RoundedRectangle(cornerRadius: 10, style: .continuous)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(
                        isSelected ? GlassworkTheme.accent : GlassworkTheme.border,
                        lineWidth: isSelected ? 1.5 : 1.0
                    )
            )
        }
        .buttonStyle(.plain)
    }

    // MARK: COLOR Section

    private var colorSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("COLOR")
                .font(.system(size: 10, weight: .semibold, design: .monospaced))
                .tracking(1.4)
                .foregroundStyle(GlassworkTheme.textSecondary)
                .padding(.horizontal, 16)

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(viewModel.availableColorProfiles) { profile in
                        let selected = (profile.id == viewModel.selectedColorProfileID)
                        Button {
                            viewModel.selectColorProfile(profile)
                        } label: {
                            Text(profile.chipLabel)
                                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                .tracking(0.6)
                                .foregroundStyle(selected ? Color.black : GlassworkTheme.textPrimary)
                                .padding(.horizontal, 12)
                                .padding(.vertical, 7)
                                .background(
                                    selected ? GlassworkTheme.accent : GlassworkTheme.surfaceElevated,
                                    in: RoundedRectangle(cornerRadius: 8, style: .continuous)
                                )
                                .overlay(
                                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                                        .strokeBorder(
                                            selected ? GlassworkTheme.accent : GlassworkTheme.border,
                                            lineWidth: 1
                                        )
                                )
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 16)
            }

            Text("Leica colour is fitted from Leica raw/JPEG pairs; not affiliated with Leica.")
                .font(.system(size: 9, weight: .regular))
                .foregroundStyle(GlassworkTheme.textTertiary)
                .lineLimit(1)
                .minimumScaleFactor(0.75)
                .padding(.horizontal, 16)
        }
    }

    // MARK: APERTURE · FOCUS Section

    private var apertureSection: some View {
        let stops = viewModel.selectedLens.isBypass
            ? [Float(1.4), 2.0, 2.8, 4.0, 5.6]
            : viewModel.selectedLens.stops
        let isBypass = viewModel.selectedLens.isBypass

        return VStack(alignment: .leading, spacing: 8) {
            Text("APERTURE · FOCUS")
                .font(.system(size: 10, weight: .semibold, design: .monospaced))
                .tracking(1.4)
                .foregroundStyle(GlassworkTheme.textSecondary)
                .padding(.horizontal, 16)

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(stops, id: \.self) { stop in
                        let selected = !isBypass && abs(viewModel.selectedStop - stop) < 0.05
                        Button {
                            viewModel.selectStop(stop)
                        } label: {
                            Text(LensOption.formatStop(stop))
                                .font(.system(size: 12, weight: .semibold, design: .monospaced))
                                .foregroundStyle(
                                    selected
                                        ? Color.black
                                        : (isBypass ? GlassworkTheme.textTertiary : GlassworkTheme.textPrimary)
                                )
                                .padding(.horizontal, 13)
                                .padding(.vertical, 7)
                                .background(
                                    selected ? GlassworkTheme.accent : GlassworkTheme.surfaceElevated,
                                    in: RoundedRectangle(cornerRadius: 8, style: .continuous)
                                )
                                .overlay(
                                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                                        .strokeBorder(
                                            selected ? GlassworkTheme.accent : GlassworkTheme.border,
                                            lineWidth: 1
                                        )
                                )
                        }
                        .buttonStyle(.plain)
                        .disabled(isBypass)
                    }
                }
                .padding(.horizontal, 16)
            }
        }
    }

    // MARK: DISTANCE MAPPING Section

    private var distanceMappingSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("DISTANCE MAPPING")
                .font(.system(size: 10, weight: .semibold, design: .monospaced))
                .tracking(1.4)
                .foregroundStyle(GlassworkTheme.textSecondary)
                .padding(.horizontal, 16)

            HStack(spacing: 4) {
                mappingSegmentButton(title: "Equiv. Mag", mapping: .equivalentMagnification)
                mappingSegmentButton(title: "Real Dist", mapping: .realDistance)
            }
            .padding(3)
            .background(GlassworkTheme.surfaceElevated, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(GlassworkTheme.border, lineWidth: 1)
            )
            .padding(.horizontal, 16)
        }
    }

    private func mappingSegmentButton(title: String, mapping: DistanceMapping) -> some View {
        let isSelected = (viewModel.selectedMapping == mapping)
        return Button {
            viewModel.selectMapping(mapping)
        } label: {
            Text(title)
                .font(.system(size: 12, weight: .semibold, design: .monospaced))
                .foregroundStyle(isSelected ? GlassworkTheme.textPrimary : GlassworkTheme.textSecondary)
                .frame(maxWidth: .infinity)
                .padding(.vertical, 7)
                .background(
                    isSelected ? GlassworkTheme.accentTint : Color.clear,
                    in: RoundedRectangle(cornerRadius: 7, style: .continuous)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 7, style: .continuous)
                        .strokeBorder(isSelected ? GlassworkTheme.accent : Color.clear, lineWidth: 1)
                )
        }
        .buttonStyle(.plain)
    }

    // MARK: Footer

    private var footerBar: some View {
        HStack {
            Text("⌖ Focus: \(viewModel.formattedFocusDistance) · Tap or drag reticle")
                .font(.system(size: 11, weight: .regular, design: .monospaced))
                .foregroundStyle(GlassworkTheme.textSecondary)
                .lineLimit(1)

            Spacer()

            Button("Reset") {
                viewModel.resetControls()
            }
            .font(.system(size: 11, weight: .semibold, design: .monospaced))
            .foregroundStyle(viewModel.isSavingOrExporting ? GlassworkTheme.accent.opacity(0.4) : GlassworkTheme.accent)
            .disabled(viewModel.isSavingOrExporting)
        }
        .padding(.horizontal, 16)
        .padding(.top, 2)
    }

    private var exportActionButton: some View {
        Button {
            viewModel.exportToPhotos()
        } label: {
            HStack(spacing: 8) {
                Image(systemName: "square.and.arrow.up")
                    .font(.system(size: 14, weight: .semibold))
                Text("Export")
                    .font(.system(size: 14, weight: .semibold))
            }
            .foregroundStyle(viewModel.canSave ? GlassworkTheme.textPrimary : GlassworkTheme.textTertiary)
            .frame(maxWidth: .infinity)
            .frame(height: 42)
            .background(GlassworkTheme.surfaceElevated, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .strokeBorder(
                        viewModel.canSave ? GlassworkTheme.border : GlassworkTheme.border.opacity(0.5),
                        lineWidth: 1
                    )
            )
        }
        .buttonStyle(.plain)
        .disabled(!viewModel.canSave)
        .padding(.horizontal, 16)
    }

    // MARK: - Overlays

    private var loadingOverlay: some View {
        ZStack {
            Color.black.opacity(0.65)
                .ignoresSafeArea()
            VStack(spacing: 12) {
                ProgressView()
                    .tint(GlassworkTheme.accent)
                    .scaleEffect(1.1)
                Text("ESTIMATING DEPTH")
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .tracking(1.6)
                    .foregroundStyle(GlassworkTheme.textPrimary)
            }
            .padding(.horizontal, 24)
            .padding(.vertical, 18)
            .background(GlassworkTheme.surface, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .strokeBorder(GlassworkTheme.border, lineWidth: 1)
            )
        }
    }

    private var exportProgressOverlay: some View {
        ZStack {
            Color.black.opacity(0.68)
                .ignoresSafeArea()
            VStack(spacing: 12) {
                Text("RENDERING FULL RESOLUTION")
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .tracking(1.4)
                    .foregroundStyle(GlassworkTheme.textPrimary)

                ProgressView(value: viewModel.exportProgress)
                    .tint(GlassworkTheme.accent)
                    .frame(width: 200)

                Text("\(Int((viewModel.exportProgress * 100).rounded()))%")
                    .font(.system(size: 12, weight: .medium, design: .monospaced))
                    .foregroundStyle(GlassworkTheme.textSecondary)
            }
            .padding(.horizontal, 24)
            .padding(.vertical, 20)
            .background(GlassworkTheme.surface, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .strokeBorder(GlassworkTheme.border, lineWidth: 1)
            )
        }
    }

    private var savingDraftOverlay: some View {
        ZStack {
            Color.black.opacity(0.65)
                .ignoresSafeArea()
            VStack(spacing: 12) {
                ProgressView()
                    .tint(GlassworkTheme.accent)
                    .scaleEffect(1.1)
                Text("SAVING DRAFT")
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .tracking(1.6)
                    .foregroundStyle(GlassworkTheme.textPrimary)
            }
            .padding(.horizontal, 24)
            .padding(.vertical, 18)
            .background(GlassworkTheme.surface, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .strokeBorder(GlassworkTheme.border, lineWidth: 1)
            )
        }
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
                    viewModel.errorMessage = nil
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
