import Foundation

/// Soft membership of a pixel's signed CoC in at most two adjacent layers.
///
/// Invariants:
/// - `lowerIndex <= upperIndex`
/// - `lowerWeight >= 0`, `upperWeight >= 0`, `lowerWeight + upperWeight == 1`
/// - If `lowerIndex == upperIndex`, then `lowerWeight == 1` and `upperWeight == 0`.
public struct LayerMembership: Sendable, Equatable {
    /// Index of the lower (more negative / nearer) bracketing layer.
    public let lowerIndex: Int
    /// Weight in `lowerIndex` (`[0, 1]`).
    public let lowerWeight: Float
    /// Index of the upper (more positive / farther) bracketing layer.
    public let upperIndex: Int
    /// Weight in `upperIndex` (`[0, 1]`).
    public let upperWeight: Float

    public init(lowerIndex: Int, lowerWeight: Float, upperIndex: Int, upperWeight: Float) {
        self.lowerIndex = lowerIndex
        self.lowerWeight = lowerWeight
        self.upperIndex = upperIndex
        self.upperWeight = upperWeight
    }
}

/// Signed CoC layer discretization shared between `ReferenceRenderer` (CPU) and the Metal port.
///
/// Layer centers are `0` plus a symmetric geometric series (`± firstRingPx * stepRatio^k`, default
/// `± 1, √2, 2, 2√2, ...` px) covering up to `maxAbsCoCPx`. Pixels with `|c_px| <= deadZonePx`
/// (default `0.5` px) belong 100% to layer `0`, transitioning linearly to `±firstRingPx`.
public struct LayerPlan: Sendable, Equatable {
    /// Signed CoC centers in pixels, sorted ascending (most negative = nearest first,
    /// most positive = farthest last).
    public let centersPx: [Float]
    /// Index of the `0 px` in-focus layer in `centersPx`.
    public let zeroIndex: Int
    /// Half-width of the dead zone around `0 px` where pixels belong 100% to layer `0`.
    public let deadZonePx: Float

    public var count: Int { centersPx.count }

    /// Indices ordered back-to-front for compositing (most positive CoC first, most negative last).
    public var backToFrontIndices: [Int] {
        Array((0..<centersPx.count).reversed())
    }

    public init(
        maxAbsCoCPx: Float,
        deadZonePx: Float = 0.5,
        firstRingPx: Float = 1.0,
        stepRatio: Float = Float(2.0).squareRoot()
    ) {
        precondition(deadZonePx >= 0, "deadZonePx must be non-negative")
        precondition(firstRingPx > deadZonePx, "firstRingPx must exceed deadZonePx")
        precondition(stepRatio > 1.0, "stepRatio must be > 1.0")

        self.deadZonePx = deadZonePx

        guard maxAbsCoCPx.isFinite, maxAbsCoCPx >= deadZonePx else {
            self.centersPx = [0.0]
            self.zeroIndex = 0
            return
        }

        var positive: [Float] = []
        let target = Double(maxAbsCoCPx)
        let r0 = Double(firstRingPx)
        let ratio = Double(stepRatio)

        for step in 0..<64 {
            let value = r0 * pow(ratio, Double(step))
            positive.append(Float(value))
            if value >= target - 1e-5 {
                break
            }
        }

        var centers: [Float] = []
        centers.reserveCapacity(positive.count * 2 + 1)
        for v in positive.reversed() {
            centers.append(-v)
        }
        centers.append(0.0)
        centers.append(contentsOf: positive)

        self.centersPx = centers
        self.zeroIndex = positive.count
    }

    /// Computes the soft bracketing membership for a pixel with signed CoC `cocPx`.
    public func membership(for cocPx: Float) -> LayerMembership {
        guard !cocPx.isNaN else {
            return LayerMembership(lowerIndex: zeroIndex, lowerWeight: 1.0, upperIndex: zeroIndex, upperWeight: 0.0)
        }
        if centersPx.count == 1 || abs(cocPx) <= deadZonePx {
            return LayerMembership(lowerIndex: zeroIndex, lowerWeight: 1.0, upperIndex: zeroIndex, upperWeight: 0.0)
        }

        let last = centersPx.count - 1
        if cocPx <= centersPx[0] {
            return LayerMembership(lowerIndex: 0, lowerWeight: 1.0, upperIndex: 0, upperWeight: 0.0)
        }
        if cocPx >= centersPx[last] {
            return LayerMembership(lowerIndex: last, lowerWeight: 1.0, upperIndex: last, upperWeight: 0.0)
        }

        // Smooth linear ramp between deadZonePx and the first ± ring
        let firstPos = centersPx[zeroIndex + 1]
        if cocPx > deadZonePx && cocPx < firstPos {
            let t = (cocPx - deadZonePx) / (firstPos - deadZonePx)
            return LayerMembership(lowerIndex: zeroIndex, lowerWeight: 1.0 - t, upperIndex: zeroIndex + 1, upperWeight: t)
        }
        let firstNeg = centersPx[zeroIndex - 1]
        if cocPx < -deadZonePx && cocPx > firstNeg {
            let t = (-cocPx - deadZonePx) / (-firstNeg - deadZonePx)
            return LayerMembership(lowerIndex: zeroIndex - 1, lowerWeight: t, upperIndex: zeroIndex, upperWeight: 1.0 - t)
        }

        // Binary search for centersPx[lo] <= cocPx <= centersPx[lo + 1]
        var lo = 0
        var hi = last
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1
            if centersPx[mid] <= cocPx {
                lo = mid
            } else {
                hi = mid
            }
        }

        if cocPx <= centersPx[lo] {
            return LayerMembership(lowerIndex: lo, lowerWeight: 1.0, upperIndex: lo, upperWeight: 0.0)
        }
        if cocPx >= centersPx[hi] {
            return LayerMembership(lowerIndex: hi, lowerWeight: 1.0, upperIndex: hi, upperWeight: 0.0)
        }

        let t = (cocPx - centersPx[lo]) / (centersPx[hi] - centersPx[lo])
        return LayerMembership(lowerIndex: lo, lowerWeight: 1.0 - t, upperIndex: hi, upperWeight: t)
    }

    /// Expands `membership(for:)` into a dense `[Float]` vector of length `count` summing to `1`.
    public func weights(for cocPx: Float) -> [Float] {
        var result = [Float](repeating: 0, count: centersPx.count)
        let m = membership(for: cocPx)
        result[m.lowerIndex] += m.lowerWeight
        result[m.upperIndex] += m.upperWeight
        return result
    }

    /// Returns the number of cascaded 2× downsample steps driven by a layer's `|c_l|` in pixels:
    /// `<= 12 → 0 (1×)`, `> 12 → 1 (2×)`, `> 32 → 2 (4×)`, `> 96 → 3 (8×)`, `> 288 → 4 (16×)`, …
    public static func cocDownsampleSteps(forAbsCoCPx absC: Float) -> Int {
        guard absC.isFinite, absC > 12.0 else { return 0 }
        if absC <= 32.0 { return 1 }
        var steps = 2
        var threshold: Float = 96.0
        while absC > threshold && steps < 12 {
            steps += 1
            threshold *= 3.0
        }
        return steps
    }
}
