import XCTest
@testable import MTPLXAppCore

final class NativeStreamRuntimeTests: XCTestCase {
    func testFastProfileContextDoesNotChangeOtherProfiles() {
        for context in [16531, 32768, 65536, 131072] {
            XCTAssertTrue(NativeStreamRuntime.supports(context: context, model: "deepseek-v4.1-flash-1017-iq1-fast"))
        }
        XCTAssertFalse(NativeStreamRuntime.supports(context: 66560, model: "deepseek-v4.1-flash-1017-iq1-fast"))
        XCTAssertFalse(NativeStreamRuntime.supports(context: 131072, model: "deepseek-v4.1-flash-1017-exl3-2.9-stream"))
        XCTAssertFalse(NativeStreamRuntime.supports(context: 131072, model: "unregistered"))
    }

    func testRegistrationMatchesOnlyDesignatedIDOrExactPath() {
        let profile = NativeStreamRuntime(
            model_id: "deepseek-v4.1-flash-1017-exl3-2.9-stream",
            model_path: "/tmp/native-pack", binary_sha256: String(repeating: "a", count: 64),
            context: 66560, ownership_dir: "/tmp/ownership")
        XCTAssertTrue(profile.matches(profile.model_id))
        XCTAssertTrue(profile.matches("/tmp/native-pack"))
        XCTAssertFalse(profile.matches("/tmp/native-pack-other"))
        XCTAssertFalse(profile.matches("deepseek-v4.1-flash-1017"))
    }

    func testQwenProfileDoesNotImplyDSpark() {
        let profile = NativeStreamRuntime(model_id: "Qwen3.8-27B-RedTeam-Q4_K_M",
            model_path: "/tmp/qwen.gguf", binary_sha256: String(repeating: "a", count: 64),
            context: 32768, ownership_dir: "/tmp/ownership", service_owner: "mtplx-qwen-redteam-service")
        XCTAssertTrue(profile.matches("/tmp/qwen.gguf"))
        XCTAssertFalse(profile.matches("deepseek-v4.1-flash-1017-exl3-2.9-stream"))
        XCTAssertNil(profile.environment)
    }

    func testOnlyRegisteredQwenFileIsComplete() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = directory.appendingPathComponent("qwen.gguf")
        try Data([1, 2, 3]).write(to: file)
        let profile = NativeStreamRuntime(model_id: "Qwen3.8-27B-RedTeam-Q4_K_M",
            model_path: file.path, binary_sha256: String(repeating: "a", count: 64),
            context: 32768, ownership_dir: directory.path)
        XCTAssertTrue(profile.hasCompleteNativeFile(at: file.path))
        XCTAssertFalse(profile.hasCompleteNativeFile(at: directory.appendingPathComponent("other.gguf").path))
        let option = try XCTUnwrap(MTPLXModelOption.localFolderModel(path: file.path))
        XCTAssertEqual(option.hfModelID, file.path)
        XCTAssertEqual(MTPLXModelOption.canonicalFolderPath(file.absoluteString), file.path)
        try FileManager.default.removeItem(at: file)
        XCTAssertFalse(profile.hasCompleteNativeFile(at: file.path))
    }

    func testRemoteAndOtherPortsCannotUseLocalRegistration() {
        XCTAssertNil(NativeStreamRuntime.registered(at: URL(string: "http://192.0.2.1:8011")!))
        XCTAssertNil(NativeStreamRuntime.registered(at: URL(string: "http://127.0.0.1:8000")!))
        XCTAssertNil(NativeStreamRuntime.registered(at: URL(string: "https://127.0.0.1:8011")!))
    }

    func testRegisteredLocalModelsAreCompletePickerOptions() throws {
        guard ProcessInfo.processInfo.environment["MTPLX_VERIFY_LOCAL_PROFILES"] == "1" else {
            throw XCTSkip("Explicit local registration check only")
        }
        for identity in ["deepseek-v4.1-flash-1017-exl3-2.9-stream", "Qwen3.8-27B-RedTeam-Q4_K_M"] {
            let profile = try XCTUnwrap(NativeStreamRuntime.registered(model: identity))
            XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: profile.model_path), identity)
            XCTAssertTrue(FileManager.default.fileExists(atPath: profile.model_path))
        }
    }

    @MainActor
    func testLiveRegisteredNativeHealth() async throws {
        guard ProcessInfo.processInfo.environment["MTPLX_VERIFY_NATIVE_HEALTH"] == "1" else {
            throw XCTSkip("Requires an explicitly started local native runtime")
        }
        let profile = try XCTUnwrap(NativeStreamRuntime.registered())
        let ownership = try profile.ownedHealth()
        let client = MTPLXAPIClient(baseURL: URL(string: "http://127.0.0.1:8011")!)
        let health = try await client.health()
        XCTAssertEqual(health.model, profile.model_id)
        XCTAssertEqual(health.modelPath, profile.model_path)
        XCTAssertEqual(health.contextWindow, profile.context)
        XCTAssertEqual(health.startup?.pid, ownership.startup?.pid)
        XCTAssertNil(health.activeRequests)
        XCTAssertTrue(health.mtpEnabled)
        XCTAssertGreaterThan(health.depth, 0)
    }

}
