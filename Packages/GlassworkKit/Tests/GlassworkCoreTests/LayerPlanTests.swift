import Foundation
import Testing
@testable import GlassworkCore

@Suite("LayerPlan")
struct LayerPlanTests {
    @Test("In-focus only plan has single zero layer")
    func singleZeroLayerWhenBelowDeadZone() {
        let plan = LayerPlan(maxAbsCoCPx: 0.4)
        #expect(plan.centersPx == [0.0])
        #expect(plan.zeroIndex == 0)

        let m = plan.membership(for: 0.2)
        #expect(m.lowerIndex == 0 && m.upperIndex == 0)
        #expect(m.lowerWeight == 1.0 && m.upperWeight == 0.0)
    }

    @Test("Geometric series centers cover maxAbsCoCPx symmetrically")
    func symmetricGeometricCenters() {
        let plan = LayerPlan(maxAbsCoCPx: 10.0)
        #expect(plan.centersPx[plan.zeroIndex] == 0.0)
        #expect(plan.centersPx.first! <= -10.0)
        #expect(plan.centersPx.last! >= 10.0)

        // Strictly ascending and symmetric around zero
        for i in 1..<plan.count {
            #expect(plan.centersPx[i] > plan.centersPx[i - 1])
        }
        for i in 0..<plan.zeroIndex {
            let mirror = plan.count - 1 - i
            #expect(abs(plan.centersPx[i] + plan.centersPx[mirror]) < 1e-5)
        }

        // First positive ring is 1.0, ratio between consecutive positive rings is sqrt(2)
        let firstPos = plan.centersPx[plan.zeroIndex + 1]
        #expect(abs(firstPos - 1.0) < 1e-5)
        for i in (plan.zeroIndex + 1)..<(plan.count - 1) {
            let ratio = plan.centersPx[i + 1] / plan.centersPx[i]
            #expect(abs(ratio - Float(2.0).squareRoot()) < 1e-5)
        }
    }

    @Test("Dead zone |c_px| < 0.5 maps 100% to layer 0")
    func deadZoneMapsToZero() {
        let plan = LayerPlan(maxAbsCoCPx: 20.0)
        for c: Float in [-0.49, -0.25, 0.0, 0.25, 0.49] {
            let w = plan.weights(for: c)
            #expect(w[plan.zeroIndex] == 1.0)
            for i in 0..<plan.count where i != plan.zeroIndex {
                #expect(w[i] == 0.0)
            }
        }
    }

    @Test("Membership weights sum to 1 and are monotone across full CoC sweep")
    func partitionOfUnityAndMonotonicity() {
        let plan = LayerPlan(maxAbsCoCPx: 25.0)
        let samples = stride(from: -30.0 as Float, through: 30.0 as Float, by: 0.05)

        var prevExpectedCenter: Float = -.infinity
        var prevCumulative = [Float](repeating: 1.0, count: plan.count)

        for c in samples {
            let m = plan.membership(for: c)
            #expect(m.lowerIndex <= m.upperIndex)
            #expect(m.lowerWeight >= 0 && m.lowerWeight <= 1)
            #expect(m.upperWeight >= 0 && m.upperWeight <= 1)
            #expect(abs((m.lowerWeight + m.upperWeight) - 1.0) < 1e-6)

            let w = plan.weights(for: c)
            let sum = w.reduce(0, +)
            #expect(abs(sum - 1.0) < 1e-6)

            // Expected center is monotonically non-decreasing in c
            var expectedCenter: Float = 0
            for i in 0..<plan.count {
                expectedCenter += w[i] * plan.centersPx[i]
            }
            #expect(expectedCenter >= prevExpectedCenter - 1e-5)
            prevExpectedCenter = expectedCenter

            // Cumulative weight sum_{k <= l} w_k(c) is monotonically non-increasing in c
            var running: Float = 0
            for l in 0..<plan.count {
                running += w[l]
                #expect(running <= prevCumulative[l] + 1e-5)
                prevCumulative[l] = running
            }
        }

        // Each individual layer weight w_l(c) is unimodal: increases up to c_l, decreases after
        for l in 0..<plan.count {
            let center = plan.centersPx[l]
            var prevW: Float = 0
            var passedPeak = false
            for c in samples {
                let wl = plan.weights(for: c)[l]
                if c < center - plan.deadZonePx {
                    #expect(wl >= prevW - 1e-5)
                } else if c > center + plan.deadZonePx {
                    if passedPeak {
                        #expect(wl <= prevW + 1e-5)
                    }
                    passedPeak = true
                }
                prevW = wl
            }
        }
    }

    @Test("CoC-driven downsample steps follow >12 -> 2x, >32 -> 4x, >96 -> 8x, >288 -> 16x")
    func cocDownsampleStepThresholds() {
        #expect(LayerPlan.cocDownsampleSteps(forAbsCoCPx: 0.0) == 0)
        #expect(LayerPlan.cocDownsampleSteps(forAbsCoCPx: 12.0) == 0)
        #expect(LayerPlan.cocDownsampleSteps(forAbsCoCPx: 12.01) == 1)
        #expect(LayerPlan.cocDownsampleSteps(forAbsCoCPx: 32.0) == 1)
        #expect(LayerPlan.cocDownsampleSteps(forAbsCoCPx: 32.01) == 2)
        #expect(LayerPlan.cocDownsampleSteps(forAbsCoCPx: 96.0) == 2)
        #expect(LayerPlan.cocDownsampleSteps(forAbsCoCPx: 96.01) == 3)
        #expect(LayerPlan.cocDownsampleSteps(forAbsCoCPx: 288.0) == 3)
        #expect(LayerPlan.cocDownsampleSteps(forAbsCoCPx: 288.01) == 4)
        #expect(LayerPlan.cocDownsampleSteps(forAbsCoCPx: 864.0) == 4)
        #expect(LayerPlan.cocDownsampleSteps(forAbsCoCPx: 864.01) == 5)
        #expect(LayerPlan.cocDownsampleSteps(forAbsCoCPx: .nan) == 0)
        #expect(LayerPlan.cocDownsampleSteps(forAbsCoCPx: .infinity) == 0)
    }
}
