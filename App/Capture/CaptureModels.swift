import CoreGraphics
import Foundation
import GlassworkCore
import UniformTypeIdentifiers

/// In-memory photo payload produced by `CaptureService` and handed directly to `EditorViewModel`.
struct CapturedPhoto: Sendable {
    let data: Data
    let contentType: UTType
}

/// Small format badge shown in the capture top bar.
enum CaptureFormatBadge: String, Sendable, Equatable {
    case proRAW12MP = "PRORAW 12MP"
    case heic = "HEIC"
    case jpeg = "JPEG"
}

/// One selectable optical/crop zoom chip (1×, 2×, 4×, 8×) mapped dynamically from the active camera.
struct CaptureLensStep: Sendable, Equatable, Identifiable {
    let displayZoom: CGFloat
    let rawZoomFactor: CGFloat
    let label: String

    var id: Int { Int(displayZoom.rounded()) }

    static let targetDisplayZooms: [Int] = [1, 2, 4, 8]

    static let defaultPlaceholders: [CaptureLensStep] = targetDisplayZooms.map { factor in
        CaptureLensStep(
            displayZoom: CGFloat(factor),
            rawZoomFactor: CGFloat(factor),
            label: "\(factor)×"
        )
    }
}

/// Sendable mirror of `AVCaptureDevice.SystemPressureState.Level`.
enum CaptureSystemPressureLevel: Sendable, Equatable {
    case nominal
    case fair
    case serious
    case critical
    case shutdown

    var noteText: String? {
        switch self {
        case .nominal, .fair:
            return nil
        case .serious:
            return "WARM DEVICE · SHOOTING AT 12MP"
        case .critical:
            return "HIGH THERMAL LOAD · SHOOTING AT 12MP"
        case .shutdown:
            return "CAMERA PAUSED · COOLING DOWN"
        }
    }
}

/// Sendable state for `AVCaptureSession` interruptions.
enum CaptureInterruptionState: Sendable, Equatable {
    case none
    case interrupted(reason: String)
}

/// Initial configuration snapshot returned by `CaptureService.configureAndStart()`.
struct CaptureSessionConfiguration: Sendable, Equatable {
    let availableLensSteps: [CaptureLensStep]
    let displayZoomFactor: CGFloat
    let formatBadge: CaptureFormatBadge
    let isProRAWEnabled: Bool
}

/// Asynchronous state events published from `CaptureService` to `CaptureViewModel`.
enum CaptureEvent: Sendable {
    case zoomChanged(displayZoom: CGFloat)
    case readinessChanged(isReady: Bool)
    case pressureChanged(CaptureSystemPressureLevel)
    case interruptionChanged(CaptureInterruptionState)
    case controlsFullscreenChanged(Bool)
    case sessionRuntimeError(String)
}

enum CaptureError: Error, LocalizedError, Sendable, Equatable {
    case cameraUnavailable
    case permissionDenied
    case configurationFailed(String)
    case sessionNotRunning
    case noPhotoData
    case captureCancelled

    var errorDescription: String? {
        switch self {
        case .cameraUnavailable:
            return "Camera unavailable on this device."
        case .permissionDenied:
            return "Camera access is denied. Enable camera access in Settings."
        case .configurationFailed(let detail):
            return "Camera setup failed: \(detail)"
        case .sessionNotRunning:
            return "Camera session is not running."
        case .noPhotoData:
            return "Captured photo contained no image data."
        case .captureCancelled:
            return "Photo capture was cancelled."
        }
    }
}

/// Pure geometric spec for the Equiv. Mag viewfinder framing guide.
struct FramingGuideSpec: Sendable, Equatable {
    /// Centred rectangle scale (`f_native / f_virtual`) in `(0, 1)`, or `nil` when `f_virtual <= f_native`.
    let scale: CGFloat?
    /// Display name of the selected virtual lens (e.g. "SUMMILUX 35").
    let lensLabel: String
    /// Selected virtual focal length in mm (0 when bypassed).
    let virtualFocalLengthMM: Float
    /// Estimated current 35 mm-equivalent native focal length in mm.
    let nativeFocalLengthMM: Float

    /// Default framing lens before `EditorViewModel.bootstrap()` populates `availableLenses`.
    static let defaultFocalLengthMM: Float = 35.0
    static let defaultLensLabel: String = "SUMMILUX 35"

    static func make(
        selectedLens: LensOption,
        hasBootstrappedLenses: Bool,
        displayZoom: CGFloat
    ) -> FramingGuideSpec {
        let clampedZoom = max(Float(displayZoom), 0.25)
        let fNative = LensMath.defaultEquivalent35mmMM * clampedZoom

        let fVirtual: Float
        let label: String
        if !selectedLens.isBypass && selectedLens.focalLengthMM > 0 {
            fVirtual = selectedLens.focalLengthMM
            label = selectedLens.headerShortName
        } else if !hasBootstrappedLenses {
            fVirtual = defaultFocalLengthMM
            label = defaultLensLabel
        } else {
            return FramingGuideSpec(
                scale: nil,
                lensLabel: selectedLens.headerShortName,
                virtualFocalLengthMM: 0,
                nativeFocalLengthMM: fNative
            )
        }

        let guideScale: CGFloat?
        if fVirtual > fNative + 0.5 {
            guideScale = CGFloat(fNative / fVirtual)
        } else {
            guideScale = nil
        }

        return FramingGuideSpec(
            scale: guideScale,
            lensLabel: label,
            virtualFocalLengthMM: fVirtual,
            nativeFocalLengthMM: fNative
        )
    }
}
