import PhotosUI
import SwiftUI

struct StartView: View {
    @Bindable var viewModel: EditorViewModel
    @State private var pickerItem: PhotosPickerItem?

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
                    PhotosPicker(
                        selection: $pickerItem,
                        matching: .images,
                        preferredItemEncoding: .current
                    ) {
                        HStack(spacing: 10) {
                            Image(systemName: "photo.on.rectangle.angled")
                                .font(.system(size: 16, weight: .semibold))
                            Text("Choose Photo")
                                .font(.system(size: 16, weight: .semibold))
                        }
                        .foregroundStyle(Color.black)
                        .frame(maxWidth: .infinity)
                        .frame(height: 54)
                        .background(GlassworkTheme.accent, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                    }
                    .buttonStyle(.plain)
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
    }
}
