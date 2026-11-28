import Foundation
import Cmlx

private let explicitMLXTestMetalLibrary: Void = {
    if let path = ProcessInfo.processInfo.environment["VMLX_TEST_METALLIB_PATH"] {
        precondition(FileManager.default.isReadableFile(atPath: path))
        precondition(mlx_metal_set_metallib_path(path) == 0)
    }
}()

func prepareMLXTestMetalLibrary() {
    _ = explicitMLXTestMetalLibrary
}

/// Holds the MLX test lock until `unlock()` or deinit.
final class MLXTestSerializationToken {
    private var unlocked = false

    func unlock() {
        guard !unlocked else { return }
        unlocked = true
        MLXMetalTestLock.releaseForToken()
    }

    deinit {
        unlock()
    }
}

/// Takes the same process-wide lock as `MLXMetalTestLock.withLock`, so tests
/// that use either entry point never run MLX work at the same time. It blocks
/// the calling thread until the lock is free.
func lockSerializedMLXTest() -> MLXTestSerializationToken {
    prepareMLXTestMetalLibrary()
    MLXMetalTestLock.takeForToken()
    return MLXTestSerializationToken()
}
