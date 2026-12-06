import GlassworkCore
import PhotosUI
import SwiftUI
import UIKit
import UniformTypeIdentifiers

struct StartView: View {
    @Bindable var viewModel: EditorViewModel
    @State private var pickerItem: PhotosPickerItem?
    @State private var isCapturePresented = false
    @State private var pendingCapture: CapturedPhoto?

    @MainActor
    private static let relativeDateFormatter: RelativeDateTimeFormatter = {
        let formatter = RelativeDateTimeFormatter()
        formatter.unitsStyle = .abbreviated
        return formatter
    }()

    @MainActor
    private static func relativeDateString(for date: Date) -> String {
        relativeDateFormatter.localizedString(for: date, relativeTo: Date())
    }

    var body: some View {
        ZStack {
            GlassworkTheme.background
                .ignoresSafeArea()

            VStack(spacing: 0) {
                Spacer(minLength: 24)

                VStack(spacing: 20) {
                    ApertureMarkView(size: viewModel.draftEntries.isEmpty ? 88 : 72)

                    VStack(spacing: 8) {
                        Text("GLASSWORK")
                            .font(.system(size: 24, weight: .semibold, design: .monospaced))
                            .tracking(5)
                            .foregroundStyle(GlassworkTheme.textPrimary)

                        Text("Full-frame optical lens emulation for iPhone photos.")
                            .font(.system(size: 14, weight: .regular))
                            .foregroundStyle(GlassworkTheme.textSecondary)
                            .multilineTextAlignment(.center)
                            .padding(.horizontal, 32)
                    }
                }

                Spacer(minLength: 24)

                VStack(spacing: 14) {
                    HStack(spacing: 12) {
                        Button {
                            pendingCapture = nil
                            isCapturePresented = true
                        } label: {
                            HStack(spacing: 8) {
                                Image(systemName: "camera.fill")
                                    .font(.system(size: 15, weight: .semibold))
                                Text("Capture")
                                    .font(.system(size: 15, weight: .semibold))
                                    .lineLimit(1)
                            }
                            .foregroundStyle(Color.black)
                            .frame(maxWidth: .infinity)
                            .frame(height: 54)
                            .background(GlassworkTheme.accent, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                        }
                        .buttonStyle(.plain)

                        PhotosPicker(
                            selection: $pickerItem,
                            matching: .images,
                            preferredItemEncoding: .current
                        ) {
                            HStack(spacing: 8) {
                                Image(systemName: "photo.on.rectangle.angled")
                                    .font(.system(size: 15, weight: .semibold))
                                Text("Choose Photo")
                                    .font(.system(size: 15, weight: .semibold))
                                    .lineLimit(1)
                                    .minimumScaleFactor(0.85)
                            }
                            .foregroundStyle(GlassworkTheme.textPrimary)
                            .frame(maxWidth: .infinity)
                            .frame(height: 54)
                            .background(GlassworkTheme.surfaceElevated, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: 14, style: .continuous)
                                    .strokeBorder(GlassworkTheme.border, lineWidth: 1)
                            )
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(.horizontal, 24)

                    Text("PRORAW DNG · HDR HEIC · DISPLAY P3")
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .tracking(1.6)
                        .foregroundStyle(GlassworkTheme.textTertiary)
                }
                .padding(.bottom, viewModel.draftEntries.isEmpty ? 40 : 22)

                if !viewModel.draftEntries.isEmpty {
                    draftsSection
                        .padding(.bottom, 24)
                }
            }

            if let error = viewModel.errorMessage {
                VStack {
                    HStack(spacing: 8) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .foregroundStyle(Color.white)
                        Text(error)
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
        .onAppear {
            viewModel.refreshDrafts()
        }
        .onChange(of: pickerItem) { _, newItem in
            guard let newItem else { return }
            pickerItem = nil
            Task {
                await viewModel.loadPickedPhoto(newItem)
            }
        }
        .fullScreenCover(
            isPresented: $isCapturePresented,
            onDismiss: {
                let captured = pendingCapture
                pendingCapture = nil
                if let captured {
                    Task {
                        await viewModel.loadCapturedPhoto(data: captured.data, type: captured.contentType)
                    }
                }
            }
        ) {
            CaptureView(
                editorViewModel: viewModel,
                onClose: {
                    pendingCapture = nil
                    isCapturePresented = false
                },
                onCaptured: { data, type in
                    guard isCapturePresented else { return }
                    pendingCapture = CapturedPhoto(data: data, contentType: type)
                    isCapturePresented = false
                }
            )
        }
        .alert(
            "Can't open this draft",
            isPresented: Binding(
                get: { viewModel.unopenableDraftAlert != nil },
                set: { presented in
                    if !presented {
                        viewModel.unopenableDraftAlert = nil
                    }
                }
            ),
            presenting: viewModel.unopenableDraftAlert
        ) { alert in
            Button("Delete", role: .destructive) {
                viewModel.deleteDraft(id: alert.id)
            }
            Button("Keep", role: .cancel) {
                viewModel.unopenableDraftAlert = nil
            }
        } message: { alert in
            Text(alert.reason)
        }
    }

    // MARK: - Drafts Strip

    private var draftsHeaderText: String {
        let count = viewModel.draftEntries.count
        if let totalBytes = viewModel.draftsTotalSizeBytes {
            let formattedSize = totalBytes.formatted(.byteCount(style: .file, spellsOutZero: false))
            return "DRAFTS · \(count) · \(formattedSize)"
        }
        return "DRAFTS · \(count)"
    }

    private var draftsSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(draftsHeaderText)
                .font(.system(size: 10, weight: .semibold, design: .monospaced))
                .tracking(1.6)
                .foregroundStyle(GlassworkTheme.textSecondary)
                .padding(.horizontal, 24)

            ScrollView(.horizontal, showsIndicators: false) {
                LazyHStack(spacing: 12) {
                    ForEach(viewModel.draftEntries) { entry in
                        draftCard(entry)
                    }
                }
                .padding(.horizontal, 24)
            }
        }
    }

    private func draftCard(_ entry: DraftEntry) -> some View {
        let draftID = entry.id
        let isUnreadable = entry.isUnreadable
        return Button {
            Task {
                await viewModel.openDraft(id: draftID)
            }
        } label: {
            VStack(alignment: .leading, spacing: 0) {
                Group {
                    if let thumbURL = viewModel.thumbnailURL(for: entry) {
                        DraftThumbnailView(
                            url: thumbURL,
                            updatedAt: entry.updatedAt
                        )
                    } else {
                        ZStack {
                            GlassworkTheme.surfaceElevated
                            Image(systemName: "exclamationmark.triangle")
                                .font(.system(size: 18, weight: .medium))
                                .foregroundStyle(Color.red.opacity(0.85))
                        }
                    }
                }
                .frame(width: 156, height: 108)
                .clipped()
                .overlay(alignment: .topLeading) {
                    if isUnreadable {
                        HStack(spacing: 4) {
                            Image(systemName: "exclamationmark.triangle.fill")
                                .font(.system(size: 8.5, weight: .bold))
                            Text("UNREADABLE")
                                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                .tracking(0.6)
                        }
                        .foregroundStyle(Color.white)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 3)
                        .background(Color.red.opacity(0.9), in: Capsule())
                        .padding(6)
                    }
                }

                VStack(alignment: .leading, spacing: 3) {
                    Text(viewModel.draftCaption(for: entry))
                        .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                        .tracking(0.3)
                        .foregroundStyle(isUnreadable ? GlassworkTheme.textSecondary : GlassworkTheme.textPrimary)
                        .lineLimit(1)
                        .minimumScaleFactor(0.75)

                    Text(Self.relativeDateString(for: entry.updatedAt))
                        .font(.system(size: 9, weight: .regular, design: .monospaced))
                        .foregroundStyle(GlassworkTheme.textTertiary)
                        .lineLimit(1)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 8)
                .frame(width: 156, alignment: .leading)
            }
            .background(GlassworkTheme.surface)
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .strokeBorder(isUnreadable ? Color.red.opacity(0.65) : GlassworkTheme.border, lineWidth: 1)
            )
        }
        .buttonStyle(.plain)
        .disabled(viewModel.isLoadingPhoto || viewModel.isEditorPresented)
        .contextMenu {
            Button(role: .destructive) {
                viewModel.deleteDraft(id: entry.id)
            } label: {
                Label("Delete draft", systemImage: "trash")
            }
        }
    }
}

private struct DraftThumbnailView: View {
    let url: URL
    let updatedAt: Date
    @State private var image: UIImage?
    @State private var decodeFailed = false

    var body: some View {
        Group {
            if let image {
                Image(uiImage: image)
                    .resizable()
                    .scaledToFill()
            } else {
                ZStack {
                    GlassworkTheme.surfaceElevated
                    Image(systemName: decodeFailed ? "exclamationmark.triangle" : "photo")
                        .font(.system(size: 18, weight: .regular))
                        .foregroundStyle(decodeFailed ? Color.red.opacity(0.85) : GlassworkTheme.textTertiary)
                }
            }
        }
        .task(id: "\(url.path)|\(updatedAt.timeIntervalSinceReferenceDate)") {
            let targetURL = url
            let data = await Task.detached(priority: .userInitiated) {
                try? Data(contentsOf: targetURL)
            }.value
            guard !Task.isCancelled else { return }
            let decoded = data.flatMap { UIImage(data: $0) }
            self.image = decoded
            self.decodeFailed = (decoded == nil)
        }
    }
}
