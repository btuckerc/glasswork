import CoreGraphics
import Metal
import MetalKit
import simd
import SwiftUI

/// Computes the exact aspect-fit rectangle of an image inside a container view.
func aspectFitRect(imageSize: CGSize, in containerSize: CGSize) -> CGRect {
    guard imageSize.width > 0, imageSize.height > 0,
          containerSize.width > 0, containerSize.height > 0
    else {
        return .zero
    }
    let imgAspect = imageSize.width / imageSize.height
    let viewAspect = containerSize.width / containerSize.height
    let fittedW: CGFloat
    let fittedH: CGFloat
    if imgAspect > viewAspect {
        fittedW = containerSize.width
        fittedH = containerSize.width / imgAspect
    } else {
        fittedH = containerSize.height
        fittedW = containerSize.height * imgAspect
    }
    let x = (containerSize.width - fittedW) * 0.5
    let y = (containerSize.height - fittedH) * 0.5
    return CGRect(x: x, y: y, width: fittedW, height: fittedH)
}

/// EDR-capable `MTKView` showing extended linear Display P3 renders with gentle highlight
/// rolloff, hold-to-compare original, and optional Turbo depth visualization.
struct MetalImageView: UIViewRepresentable {
    let imageTexture: TextureBox?
    let depthTexture: TextureBox?
    let showDepthView: Bool
    let focusDistanceMeters: Float
    /// True only when a non-native colour profile's tone curve already produced SDR display-linear
    /// Display P3 `[0, 1]` (`renderedInput == false`); false for native, original, and rendered inputs.
    var isDisplayLinear: Bool = false
    /// Called if the view's display pipeline can't be built, so the editor shows an error instead of a blank preview.
    var onDisplayError: @MainActor (String) -> Void = { _ in }
    /// True when the frame shows the lens render (not the original or the depth overlay); only
    /// such frames may clear a display failure.
    var showsRenderedResult = false
    /// Called when such a frame completes successfully, so a transient draw failure doesn't lock Done.
    var onDisplayRecovered: @MainActor () -> Void = {}

    func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView()
        let device = MTLCreateSystemDefaultDevice()
        view.device = device
        view.colorPixelFormat = .rgba16Float
        view.isPaused = true
        view.enableSetNeedsDisplay = true
        view.framebufferOnly = true
        view.clearColor = MTLClearColor(red: 0.0028, green: 0.0028, blue: 0.0033, alpha: 1.0)
        view.backgroundColor = UIColor(red: 0.035, green: 0.035, blue: 0.043, alpha: 1.0)

        if let metalLayer = view.layer as? CAMetalLayer {
            metalLayer.wantsExtendedDynamicRangeContent = true
            metalLayer.pixelFormat = .rgba16Float
            metalLayer.colorspace = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3)
        }

        do {
            try context.coordinator.configure(device: device, pixelFormat: view.colorPixelFormat)
        } catch {
            let message = "Preview display failed: \(error.localizedDescription)"
            let report = onDisplayError
            Task { @MainActor in report(message) }
        }
        view.delegate = context.coordinator
        return view
    }

    func updateUIView(_ uiView: MTKView, context: Context) {
        if let metalLayer = uiView.layer as? CAMetalLayer {
            metalLayer.wantsExtendedDynamicRangeContent = true
        }
        context.coordinator.imageTexture = imageTexture
        context.coordinator.depthTexture = depthTexture
        context.coordinator.showDepthView = showDepthView
        context.coordinator.focusDistanceMeters = focusDistanceMeters
        context.coordinator.isDisplayLinear = isDisplayLinear
        context.coordinator.onDisplayError = onDisplayError
        context.coordinator.onDisplayRecovered = onDisplayRecovered
        context.coordinator.showsRenderedResult = showsRenderedResult
        uiView.setNeedsDisplay()
    }

    @MainActor
    final class Coordinator: NSObject, MTKViewDelegate {
        private var commandQueue: (any MTLCommandQueue)?
        private var renderPipeline: (any MTLRenderPipelineState)?

        var imageTexture: TextureBox?
        var depthTexture: TextureBox?
        var showDepthView: Bool = false
        var focusDistanceMeters: Float = 2.0
        var isDisplayLinear: Bool = false
        var onDisplayError: @MainActor (String) -> Void = { _ in }
        var onDisplayRecovered: @MainActor () -> Void = {}
        /// Frames are numbered so only a frame newer than the last failure can clear it.
        var showsRenderedResult = false
        private var frameSerial = 0
        private var lastFailedSerial = -1

        private func frameFailed(_ serial: Int, _ message: String) {
            lastFailedSerial = max(lastFailedSerial, serial)
            onDisplayError(message)
        }

        private func frameSucceeded(_ serial: Int, showedResult: Bool) {
            if showedResult && serial > lastFailedSerial { onDisplayRecovered() }
        }

        func configure(device: (any MTLDevice)?, pixelFormat: MTLPixelFormat) throws {
            guard let device else { throw MetalContextError.metalUnavailable }
            guard let queue = device.makeCommandQueue() else { throw MetalContextError.commandQueueUnavailable }
            self.commandQueue = queue
            self.renderPipeline = try MetalContext.makeDisplayRenderPipeline(
                device: device,
                colorPixelFormat: pixelFormat
            )
        }

        nonisolated func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
            MainActor.assumeIsolated {
                view.setNeedsDisplay()
            }
        }

        nonisolated func draw(in view: MTKView) {
            MainActor.assumeIsolated {
                self.drawOnMainActor(in: view)
            }
        }

        private func drawOnMainActor(in view: MTKView) {
            guard let queue = commandQueue, let pipeline = renderPipeline else { return }
            guard let rpd = view.currentRenderPassDescriptor, let drawable = view.currentDrawable else {
                // No drawable: the frame wasn't shown, so treat it like any other display failure
                // (the next successful lens frame clears it).
                frameSerial += 1
                frameFailed(frameSerial, "Preview display failed: no drawable available.")
                return
            }

            let primaryTex = imageTexture?.texture
            let secondaryTex = depthTexture?.texture ?? primaryTex
            guard let activeImageTex = primaryTex ?? secondaryTex else {
                // Draw empty dark background cleanly
                if let cb = queue.makeCommandBuffer(),
                   let enc = cb.makeRenderCommandEncoder(descriptor: rpd)
                {
                    enc.endEncoding()
                    cb.present(drawable)
                    cb.commit()
                }
                return
            }

            let drawableW = CGFloat(drawable.texture.width)
            let drawableH = CGFloat(drawable.texture.height)
            let fitted = aspectFitRect(
                imageSize: CGSize(width: activeImageTex.width, height: activeImageTex.height),
                in: CGSize(width: drawableW, height: drawableH)
            )

            let scaleX = drawableW > 0 ? Float(fitted.width / drawableW) : 1.0
            let scaleY = drawableH > 0 ? Float(fitted.height / drawableH) : 1.0
            let offX = drawableW > 0 ? Float(fitted.minX / drawableW) : 0.0
            let offY = drawableH > 0 ? Float(fitted.minY / drawableH) : 0.0

            let screenHeadroom = Float(view.window?.windowScene?.screen.currentEDRHeadroom ?? 1.0)
            var uniforms = DisplayUniforms(
                imageScale: SIMD2<Float>(max(scaleX, 1e-4), max(scaleY, 1e-4)),
                imageOffset: SIMD2<Float>(offX, offY),
                mode: (showDepthView && depthTexture != nil) ? 1 : 0,
                edrHeadroom: max(screenHeadroom, 1.0),
                focusDistanceMeters: focusDistanceMeters,
                skipToneMap: isDisplayLinear ? 1 : 0
            )

            frameSerial += 1
            let serial = frameSerial
            let showedResult = showsRenderedResult && !(showDepthView && depthTexture != nil)
            guard let cb = queue.makeCommandBuffer(),
                  let enc = cb.makeRenderCommandEncoder(descriptor: rpd)
            else {
                frameFailed(serial, "Preview display failed: Metal could not encode the frame.")
                return
            }
            cb.addCompletedHandler { [weak self] buffer in
                let failed = buffer.status == .error
                let message = "Preview display failed: \(buffer.error?.localizedDescription ?? "GPU error")"
                Task { @MainActor in
                    if failed { self?.frameFailed(serial, message) } else { self?.frameSucceeded(serial, showedResult: showedResult) }
                }
            }

            enc.setRenderPipelineState(pipeline)
            enc.setFragmentTexture(activeImageTex, index: 0)
            enc.setFragmentTexture(secondaryTex ?? activeImageTex, index: 1)
            enc.setFragmentBytes(&uniforms, length: MemoryLayout<DisplayUniforms>.stride, index: 0)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()

            cb.present(drawable)
            cb.commit()
        }
    }
}
