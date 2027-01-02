import Foundation
import Testing
import os

/// The MLX test lock's own contract: one holder at a time across every entry point, the async
/// body runs in the caller's task, and an async holder finishes even when blocked waiters fill the
/// cooperative pool. These tests issue no MLX work. `MLXMetalTestLockTests` covers the flock
/// underneath: holders that die, waiters in turn, a deleted lock file.
@Suite("MLX Metal test lock contract", .serialized)
struct MLXMetalTestLockContractTests {
    @TaskLocal static var marker: Int?

    // Block the calling thread. Async code may not call these directly; this test blocks
    // cooperative threads on purpose.
    private static func block(on semaphore: DispatchSemaphore) { semaphore.wait() }
    private static func block(for seconds: TimeInterval) { Thread.sleep(forTimeInterval: seconds) }

    @Test("the async body runs in the caller's task and sees its task-local values")
    func asyncBodyKeepsTaskLocals() async throws {
        let seen = try await Self.$marker.withValue(7) {
            try await MLXMetalTestLock.withLock { Self.marker }
        }
        #expect(seen == 7)
    }

    @Test("an issue recorded in the async body belongs to the test that holds the lock")
    func asyncBodyKeepsTestContext() async throws {
        let inside = try await MLXMetalTestLock.withLock { Test.current?.name }
        #expect(inside != nil)
        #expect(inside == Test.current?.name)
    }

    /// Two holders, one through the sync `withLock`, one through `lockSerializedMLXTest`, each
    /// holding for 50 ms. If the two entry points exclude each other, at most one is inside.
    @Test("withLock and lockSerializedMLXTest exclude each other")
    func entryPointsExcludeEachOther() {
        let inside = OSAllocatedUnfairLock(initialState: (now: 0, most: 0))
        let enter: @Sendable () -> Void = {
            inside.withLock { $0.now += 1; $0.most = max($0.most, $0.now) }
        }
        let leave: @Sendable () -> Void = { inside.withLock { $0.now -= 1 } }
        let group = DispatchGroup()
        let start = DispatchSemaphore(value: 0)
        for _ in 0 ..< 3 {
            DispatchQueue.global().async(group: group) {
                start.wait()
                MLXMetalTestLock.withLock {
                    enter()
                    Thread.sleep(forTimeInterval: 0.05)
                    leave()
                }
            }
            DispatchQueue.global().async(group: group) {
                start.wait()
                let token = lockSerializedMLXTest()
                enter()
                Thread.sleep(forTimeInterval: 0.05)
                leave()
                token.unlock()
            }
        }
        for _ in 0 ..< 6 { start.signal() }
        #expect(group.wait(timeout: .now() + 10) == .success)
        #expect(inside.withLock { $0.most } == 1)
    }

    /// T-336's deadlock, made deterministic and bounded. Tasks blocked on a gate fill every
    /// cooperative thread, and then the test takes the lock through the async `withLock`. Its body
    /// must run while the pool is still full. A watchdog opens the gate after 5 s either way, so a
    /// lock whose body needs a cooperative thread fails this test, not hangs it.
    ///
    /// Off by default: it takes every cooperative thread of the process, so tests that run beside
    /// it stall. Run it alone with VMLX_TEST_LOCK_STARVATION=1.
    @Test(
        "the async body runs while blocked tasks fill the cooperative pool",
        .enabled(if: ProcessInfo.processInfo.environment["VMLX_TEST_LOCK_STARVATION"] == "1"))
    func asyncBodyRunsWithAFullPool() async throws {
        let blockers = ProcessInfo.processInfo.activeProcessorCount + 4
        let gate = DispatchSemaphore(value: 0)
        let bodyRan = DispatchSemaphore(value: 0)
        let ranWhileFull = OSAllocatedUnfairLock(initialState: false)
        // The watchdog has a thread of its own. On DispatchQueue.global() it did not start
        // while the blockers held the cooperative threads, and the run hung.
        let watchdog = Thread {
            let result = bodyRan.wait(timeout: .now() + 5)
            ranWhileFull.withLock { $0 = (result == .success) }
            for _ in 0 ..< blockers { gate.signal() }
        }
        watchdog.start()
        for _ in 0 ..< blockers {
            Task.detached { Self.block(on: gate) }
        }
        // Block this thread, not suspend: the blockers take every other cooperative thread, and
        // this one goes to the next blocker when the test suspends in withLock.
        Self.block(for: 0.1)
        try await MLXMetalTestLock.withLock { bodyRan.signal() }
        #expect(ranWhileFull.withLock { $0 })
    }
}
