// Oracle harness for the Metal renderer (macOS):
//   oracle depth  <mlmodelc> <image> <out.bin>            Depth Pro 2 on the Mac GPU -> Float32 inverse depth
//   oracle render <image> <inv.bin> <psfdir> <lens> <stop> <focus_m> <equiv|real> <out.png>
//   oracle diff   <a.png> <b.png> <maxMeanAbs>             mean |a-b| (8-bit, b resized to a); exit 1 if above
//   oracle colorpair <raw.dng> <camera.jpg> <out-prefix> <width>
//        Leica-style colour fitting data: the DNG decoded scene-linear (CIRAWFilter, boost 0, no local tone
//        map, DNG matrices + as-shot WB) and the camera's own JPEG, both resized to <width> and written as
//        little-endian Float32 linear Display P3 RGB (<prefix>.scene.f32, <prefix>.camera.f32) + <prefix>.json.
// The iOS simulator's Core ML returns zeros for Depth Pro 2, so depth comes from the Mac.
import CoreImage
import CoreML
import Foundation
import GlassworkCore

let args = CommandLine.arguments
let ctx = CIContext()
let W = 1024, H = 768

func fail(_ message: String) -> Never { FileHandle.standardError.write(Data((message + "\n").utf8)); exit(2) }

func pixels(_ url: String, width: Int, height: Int, space: CFString) -> [Float] {
    // Apply EXIF orientation so depth matches the upright image the app processes.
    guard let image = CIImage(contentsOf: URL(filePath: url), options: [.applyOrientationProperty: true]) else { fail("cannot read \(url)") }
    let scale = max(CGFloat(width) / image.extent.width, CGFloat(height) / image.extent.height)
    let scaled = image.transformed(by: .init(scaleX: scale, y: scale))
    let ox = (scaled.extent.width - CGFloat(width)) / 2, oy = (scaled.extent.height - CGFloat(height)) / 2
    var px = [Float](repeating: 0, count: width * height * 4)
    ctx.render(scaled, toBitmap: &px, rowBytes: width * 16,
               bounds: CGRect(x: ox, y: oy, width: CGFloat(width), height: CGFloat(height)),
               format: .RGBAf, colorSpace: CGColorSpace(name: space))
    return px
}

switch args.dropFirst().first {
case "depth" where args.count == 5:
    let config = MLModelConfiguration()
    config.computeUnits = .cpuAndGPU
    let model = try MLModel(contentsOf: URL(filePath: args[2]), configuration: config)
    let shape = model.modelDescription.inputDescriptionsByName["frame"]!.multiArrayConstraint!.shape.map(\.intValue)
    let (h, w) = (shape[2], shape[3])
    let px = pixels(args[3], width: w, height: h, space: CGColorSpace.sRGB)
    let frame = try MLMultiArray(shape: [1, 3, NSNumber(value: h), NSNumber(value: w)], dataType: .float16)
    for y in 0..<h { for x in 0..<w { for c in 0..<3 {
        frame[[0, c, y, x] as [NSNumber]] = NSNumber(value: px[(y * w + x) * 4 + c])
    } } }
    let out = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["frame": MLFeatureValue(multiArray: frame)]))
    let inv = MLShapedArray<Float>(converting: out.featureValue(for: "inverse_depth")!.multiArrayValue!).scalars
    try inv.withUnsafeBytes { try Data($0).write(to: URL(filePath: args[4])) }
    print("depth \(w)x\(h) inverse range \(inv.min()!)...\(inv.max()!)")
case "render" where args.count == 10:
    let px = pixels(args[2], width: W, height: H, space: CGColorSpace.linearSRGB)
    var rgb = [Float](); rgb.reserveCapacity(W * H * 3)
    for i in 0..<(W * H) { rgb += [px[i * 4], px[i * 4 + 1], px[i * 4 + 2]] }
    let inv = try Data(contentsOf: URL(filePath: args[3])).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    guard inv.count == W * H else { fail("inverse depth must be \(W)x\(H) Float32") }
    let fPx = LensMath.fPx(fromEquivalent35mm: 24, width: W, height: H)
    let depth = DepthMap(width: W, height: H, inverseDepths: inv, fPxModel: fPx, modelWidth: W)
    let bank = try PSFBank(directoryURL: URL(filePath: args[4]))
    let options = RenderOptions(mapping: args[8] == "real" ? .realDistance : .equivalentMagnification)
    let out = try ReferenceRenderer().render(image: RGBImage(width: W, height: H, interleavedRGB: rgb), depth: depth, fPx: fPx,
                                             bank: bank, lensID: args[5], stop: Float(args[6])!,
                                             focusDistanceMeters: Float(args[7])!, options: options)
    var o = [Float](repeating: 1, count: W * H * 4)
    for i in 0..<(W * H) { let p = out.pixels[i]; o[i * 4] = p.x; o[i * 4 + 1] = p.y; o[i * 4 + 2] = p.z }
    let image = CIImage(bitmapData: Data(bytes: o, count: o.count * 4), bytesPerRow: W * 16,
                        size: CGSize(width: W, height: H), format: .RGBAf, colorSpace: CGColorSpace(name: CGColorSpace.linearSRGB))
    try ctx.writePNGRepresentation(of: image, to: URL(filePath: args[9]), format: .RGBA8, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!)
    print("reference render written to \(args[9])")
case "diff" where args.count == 5:
    let a = pixels(args[2], width: W, height: H, space: CGColorSpace.sRGB)
    let b = pixels(args[3], width: W, height: H, space: CGColorSpace.sRGB)
    var sum: Double = 0
    for i in 0..<(W * H) { for c in 0..<3 { sum += Double(abs(a[i * 4 + c] - b[i * 4 + c])) } }
    let mean = sum / Double(W * H * 3) * 255
    let limit = Double(args[4])!
    print(String(format: "mean |gpu - reference| = %.2f / 255 (limit %.2f)", mean, limit))
    exit(mean <= limit ? 0 : 1)
case "colorpair" where args.count == 6:
    let width = Int(args[5])!
    guard let raw = CIRAWFilter(imageURL: URL(filePath: args[2])) else { fail("cannot open DNG \(args[2])") }
    raw.boostAmount = 0
    raw.localToneMapAmount = 0
    raw.isGamutMappingEnabled = false
    raw.extendedDynamicRangeAmount = 1
    guard let scene = raw.outputImage else { fail("DNG decode failed") }
    guard let jpeg = CIImage(contentsOf: URL(filePath: args[3]), options: [.applyOrientationProperty: true]) else { fail("cannot read JPEG") }
    let height = Int((Double(width) * jpeg.extent.height / jpeg.extent.width).rounded())
    let space = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3)!
    func render(_ image: CIImage) -> [Float] {
        // Fit inside width x height (same aspect as the JPEG), centred.
        let s = min(CGFloat(width) / image.extent.width, CGFloat(height) / image.extent.height)
        let t = image.transformed(by: .init(translationX: -image.extent.minX, y: -image.extent.minY)).transformed(by: .init(scaleX: s, y: s))
        let ox = (t.extent.width - CGFloat(width)) / 2, oy = (t.extent.height - CGFloat(height)) / 2
        var px = [Float](repeating: 0, count: width * height * 4)
        ctx.render(t, toBitmap: &px, rowBytes: width * 16, bounds: CGRect(x: ox, y: oy, width: CGFloat(width), height: CGFloat(height)), format: .RGBAf, colorSpace: space)
        var rgb = [Float](); rgb.reserveCapacity(width * height * 3)
        for i in 0..<(width * height) { rgb += [px[i * 4], px[i * 4 + 1], px[i * 4 + 2]] }
        return rgb
    }
    let s = render(scene), c = render(jpeg)
    try s.withUnsafeBytes { try Data($0).write(to: URL(filePath: args[4] + ".scene.f32")) }
    try c.withUnsafeBytes { try Data($0).write(to: URL(filePath: args[4] + ".camera.f32")) }
    let meta: [String: Any] = ["width": width, "height": height, "dng": URL(filePath: args[2]).lastPathComponent,
                               "jpeg": URL(filePath: args[3]).lastPathComponent, "space": "linear Display P3",
                               "sceneExtent": [scene.extent.width, scene.extent.height], "jpegExtent": [jpeg.extent.width, jpeg.extent.height]]
    try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys]).write(to: URL(filePath: args[4] + ".json"))
    print("colorpair \(width)x\(height) scene \(Int(scene.extent.width))x\(Int(scene.extent.height)) jpeg \(Int(jpeg.extent.width))x\(Int(jpeg.extent.height))")
default:
    fail("usage: oracle depth <mlmodelc> <image> <out.bin> | render <image> <inv.bin> <psfdir> <lens> <stop> <focus_m> <equiv|real> <out.png> | diff <a.png> <b.png> <max> | colorpair <raw.dng> <camera.jpg> <out-prefix> <width>")
}
