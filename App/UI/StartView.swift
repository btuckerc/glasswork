import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

struct StartView: View {
    @Bindable var viewModel: EditorViewModel
    @State private var pickerItem: PhotosPickerItem?
    @State private var isCapturePresented = false
    @State private var pendingCapture: CapturedPhoto?

    var body: some View {
        ZStack {
            GlassworkTheme.background
                .ignoresSafeArea()

            VStack(spacing: 0) {
                Spacer()

                VStack(spacing: 20) {
                    ApertureMarkView(size: 88)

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

                Spacer()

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
                .padding(.bottom, 40)
            }

            if let error = viewModel.errorMessage {
                VStack {
                    Spacer()
                    Text(error)
                        .font(.system(size: 12, weight: .medium, design: .monospaced))
                        .foregroundStyle(GlassworkTheme.textPrimary)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 10)
                        .background(Color.red.opacity(0.85), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                        .padding(.bottom, 120)
                        .padding(.horizontal, 24)
                }
            }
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
    }
}
