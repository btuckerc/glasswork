import SwiftUI

@main
struct GlassworkApp: App {
    @State private var viewModel = EditorViewModel()
    @State private var hasBootstrapped = false

    var body: some Scene {
        WindowGroup {
            Group {
                if viewModel.isEditorPresented {
                    EditorView(viewModel: viewModel)
                } else {
                    StartView(viewModel: viewModel)
                }
            }
            .preferredColorScheme(.dark)
            .task {
                guard !hasBootstrapped else { return }
                hasBootstrapped = true
                #if DEBUG
                if let smoke = SmokeHookConfig.parseFromProcessArguments() {
                    await viewModel.runSmokeHook(smoke)
                    return
                }
                #endif
                await viewModel.bootstrap()
            }
        }
    }
}
