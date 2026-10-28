import Foundation
import Darwin

/// Explicit local registration; never treats an arbitrary OpenAI server as app-owned.
struct NativeStreamRuntime: Decodable {
    let model_id: String
    let model_path: String
    let binary_sha256: String
    let context: Int
    let ownership_dir: String
    var backend: String? = nil
    var mtp_depth: Int? = nil
    var service_owner: String? = nil
    var environment: [String: String]? = nil

    static func registered(model: String? = nil) -> NativeStreamRuntime? {
        let directory = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".mtplx/runtimes")
        let known = [("deepseek-v4.1-flash-1017-iq1-fast.json", "deepseek-v4.1-flash-1017-iq1-fast"),
                     ("deepseek-v4.1-flash-1017.json", "deepseek-v4.1-flash-1017-exl3-2.9-stream"),
                     ("qwen3.8-27b-redteam.json", "Qwen3.8-27B-RedTeam-Q4_K_M")]
        for (name, identity) in known {
            guard let data = try? Data(contentsOf: directory.appendingPathComponent(name)),
                  let profile = try? JSONDecoder().decode(Self.self, from: data),
                  profile.model_id == identity, supports(context: profile.context, model: identity),
                  profile.model_path.hasPrefix("/"), profile.ownership_dir.hasPrefix("/") else { continue }
            if let model {
                if profile.matches(model) { return profile }
            } else {
                let receipt = URL(fileURLWithPath: profile.ownership_dir).appendingPathComponent("gpu-reservation.json")
                if let bytes = try? Data(contentsOf: receipt),
                   let r = try? JSONSerialization.jsonObject(with: bytes) as? [String: Any],
                   r["model_id"] as? String == identity, r["model_path"] as? String == profile.model_path {
                    return profile
                }
            }
        }
        return nil
    }

    static func supports(context: Int, model: String) -> Bool {
        switch model {
        case "deepseek-v4.1-flash-1017-iq1-fast":
            return [16531, 32768, 65536, 131072].contains(context)
        case "deepseek-v4.1-flash-1017-exl3-2.9-stream":
            return context == 66560
        case "Qwen3.8-27B-RedTeam-Q4_K_M":
            return context == 131072
        default:
            return false
        }
    }

    func matches(_ model: String) -> Bool {
        model == model_id || NSString(string: model).expandingTildeInPath == model_path
    }

    /// Only this explicitly registered GGUF is a complete native file install.
    func hasCompleteNativeFile(at path: String) -> Bool {
        if model_id == "deepseek-v4.1-flash-1017-iq1-fast", matches(path) {
            return FileManager.default.fileExists(atPath: URL(fileURLWithPath: path).appendingPathComponent("config.json").path)
        }
        guard model_id == "Qwen3.8-27B-RedTeam-Q4_K_M",
              URL(fileURLWithPath: path).standardizedFileURL.resolvingSymlinksInPath()
                == URL(fileURLWithPath: model_path).standardizedFileURL.resolvingSymlinksInPath(),
              URL(fileURLWithPath: model_path).pathExtension.lowercased() == "gguf" else { return false }
        var directory: ObjCBool = false
        return FileManager.default.fileExists(atPath: model_path, isDirectory: &directory) && !directory.boolValue
    }

    static func registered(at url: URL) -> NativeStreamRuntime? {
        guard url.scheme == "http", url.host == "127.0.0.1", url.port == 8011 else { return nil }
        return registered()
    }

    /// A live, launch-tagged supervisor owns the native listener and its child.
    func ownedHealth() throws -> HealthPayload {
        let file = URL(fileURLWithPath: ownership_dir).appendingPathComponent("gpu-reservation.json")
        let data = try Data(contentsOf: file)
        guard let r = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              r["owner"] as? String == (service_owner ?? "mtplx-deepseek-1017-service"),
              r["GPU_active"] as? Bool == true,
              r["model_path"] as? String == model_path,
              r["model_id"] as? String == model_id,
              r["binary_sha256"] as? String == binary_sha256,
              r["port"] as? Int == 8011,
              let pid = r["pid"] as? Int, pid > 1,
              let child = r["gpu_pid"] as? Int, child > 1,
              let launch = r["launch_id"] as? String, !launch.isEmpty,
              let updated = r["updated_unix"] as? Double,
              abs(Date().timeIntervalSince1970 - updated) < 20,
              kill(pid_t(pid), 0) == 0, kill(pid_t(child), 0) == 0,
              DaemonSupervisor.appLaunchID(ofProcess: pid_t(pid)) == launch,
              let started = r["started_at"] as? Double else { throw MTPLXAPIClientError.invalidResponse }
        // Dashboard telemetry is unavailable: no fabricated snapshot or GPU gauges.
        let strictDSpark = environment?["MLX_SERVE_DSV4_DSPARK"] == "1"
            || model_id == "deepseek-v4.1-flash-1017-iq1-fast"
        let depth = mtp_depth ?? (strictDSpark ? 5 : 0)
        let payload: [String: Any] = [
            "ok": true, "model": model_id, "model_path": model_path,
            "generation_mode": depth > 0 ? "speculative" : "native",
            "load_mtp": depth > 0, "mtp_enabled": depth > 0,
            "depth": depth,
            "profile": ["backend": backend ?? "mlx-stream", "telemetry_available": false,
                        "acceptance": strictDSpark ? "exact" : "none",
                        "controls": "registered fixed profile"],
            "context_window": context, "reasoning_parser": "native",
            "startup": ["launch_id": launch, "pid": pid, "started_at": started, "model_id": model_id]
        ]
        return try JSONDecoder().decode(HealthPayload.self, from: JSONSerialization.data(withJSONObject: payload))
    }
}

actor NativeStreamModelValidation {
    static let shared = NativeStreamModelValidation()
    private var launches: Set<String> = []
    func contains(_ launch: String) -> Bool { launches.contains(launch) }
    func record(_ launch: String) { launches.insert(launch) }
}
