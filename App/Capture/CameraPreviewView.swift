import AVFoundation
import SwiftUI
import UIKit

/// Main-actor UI target that receives the capture session for live preview rendering.
@MainActor
protocol PreviewTarget: AnyObject {
    func setSession(_ session: AVCaptureSession)
}

/// Sendable handle exported by `CaptureService` to attach its actor-isolated `AVCaptureSession`
/// to a main-actor `AVCaptureVideoPreviewLayer` without exposing the session directly.
protocol PreviewSource: Sendable {
    @MainActor
    func connect(to target: any PreviewTarget)
}

/// UIKit container whose backing layer is an `AVCaptureVideoPreviewLayer`.
@MainActor
final class CameraPreviewUIView: UIView, PreviewTarget {
    override class var layerClass: AnyClass {
        AVCaptureVideoPreviewLayer.self
    }

    var videoPreviewLayer: AVCaptureVideoPreviewLayer {
        guard let previewLayer = layer as? AVCaptureVideoPreviewLayer else {
            fatalError("Expected AVCaptureVideoPreviewLayer backing layer")
        }
        return previewLayer
    }

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = .black
        videoPreviewLayer.videoGravity = .resizeAspectFill
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    func setSession(_ session: AVCaptureSession) {
        videoPreviewLayer.session = session
        if let connection = videoPreviewLayer.connection,
           connection.isVideoRotationAngleSupported(90)
        {
            connection.videoRotationAngle = 90
        }
    }
}

/// SwiftUI bridge around `AVCaptureVideoPreviewLayer` following the Apple AVCam pattern.
@MainActor
struct CameraPreviewView: UIViewRepresentable {
    let previewSource: any PreviewSource

    func makeUIView(context: Context) -> CameraPreviewUIView {
        let view = CameraPreviewUIView()
        previewSource.connect(to: view)
        return view
    }

    func updateUIView(_ uiView: CameraPreviewUIView, context: Context) {}
}
