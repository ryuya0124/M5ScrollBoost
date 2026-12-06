import AppKit
import CoreGraphics
import IOKit.ps
import Metal
import SwiftUI

enum BoostMode: String, CaseIterable, Identifiable {
    case off
    case onScroll = "on_scroll"
    case onActivity = "on_activity"
    case always

    var id: String { rawValue }

    var label: String {
        switch self {
        case .off: return "Off"
        case .onScroll: return "On scroll"
        case .onActivity: return "On scroll & pointer"
        case .always: return "Always"
        }
    }

    static func restored(from value: String?) -> BoostMode {
        if let value, let mode = Self(rawValue: value) { return mode }
        if value == "Continuous" { return .always }
        return allCases.first(where: { $0.label == value }) ?? .onActivity
    }
}

enum BoostStrength: String, CaseIterable, Identifiable {
    case gentle
    case balanced

    var id: String { rawValue }

    var label: String {
        switch self {
        case .gentle: return "Gentle"
        case .balanced: return "Balanced"
        }
    }

    static func restored(from value: String?) -> BoostStrength {
        if let value, let strength = Self(rawValue: value) { return strength }
        switch value {
        case "Gentle", "Gentle [blit 4B, 3-deep]": return .gentle
        case "Balanced", "Balanced [sin/cos 4K, 3-deep]": return .balanced
        case "strong", "Strong": return .balanced
        default: return .gentle
        }
    }

    var threadCount: Int {
        switch self {
        case .gentle: return 4_096
        case .balanced: return 8_192
        }
    }

    var iterations: UInt32 {
        switch self {
        case .gentle: return 64
        case .balanced: return 128
        }
    }

    var queuedBufferCount: Int {
        switch self {
        case .gentle, .balanced: return 2
        }
    }

    /// コマンドバッファの投入間隔（ナノ秒）。
    /// 160Hz (6.25ms) より短い間隔で投入することで GPU DVFS を維持しつつ、
    /// 無制限連打による CPU 高負荷（約 80%）を防ぐ。
    var submitIntervalNanoseconds: UInt64 {
        switch self {
        case .gentle: return 3_000_000    // 約 333 Hz
        case .balanced: return 4_000_000  // 約 250 Hz
        }
    }

    /// Gentle submits a four-byte blit; Balanced uses compute.
    /// Paced submissions keep the GPU awake across high-refresh frames
    /// without spinning a CPU core on back-to-back completion callbacks.
    var isBlit: Bool {
        switch self {
        case .gentle: return true
        case .balanced: return false
        }
    }
}

struct DisplayInfo: Equatable {
    let id: CGDirectDisplayID
    let frame: NSRect
    let name: String
    let pixelWidth: Int
    let pixelHeight: Int
    let refreshRate: Double
    let isBuiltin: Bool
    let isTarget: Bool
    let summary: String

    init(
        id: CGDirectDisplayID,
        frame: NSRect,
        name: String,
        pixelWidth: Int,
        pixelHeight: Int,
        refreshRate: Double,
        isBuiltin: Bool
    ) {
        self.id = id
        self.frame = frame
        self.name = name
        self.pixelWidth = pixelWidth
        self.pixelHeight = pixelHeight
        self.refreshRate = refreshRate
        self.isBuiltin = isBuiltin

        let isHighRefresh = refreshRate >= 100
        let isStudioDisplayXDR = name.localizedCaseInsensitiveContains("Studio Display XDR")

        // CoreGraphics は可変リフレッシュレートの Studio Display XDR モードで 0 Hz を返すことがある。
        self.isTarget = !isBuiltin && (isHighRefresh || (refreshRate == 0 && isStudioDisplayXDR))

        let rate = refreshRate > 0 ? String(format: "%.0f Hz", refreshRate) : "adaptive rate"
        self.summary = "\(name): \(pixelWidth)×\(pixelHeight), \(rate)"
    }
}

protocol BoostEngineControlling: AnyObject {
    func setTelemetryHandler(_ handler: @escaping (Double) -> Void)
    func start(strength requestedStrength: BoostStrength)
    func updateStrength(_ requestedStrength: BoostStrength)
    func stop()
}

struct BoostEnvironment {
    var displays: () -> [DisplayInfo]
    var isUsingACPower: () -> Bool
    var thermalState: () -> ProcessInfo.ThermalState
    var mouseLocation: () -> NSPoint
    var nowNanoseconds: () -> UInt64

    static let live = BoostEnvironment(
        displays: BoostController.systemDisplayInfos,
        isUsingACPower: BoostController.systemIsUsingACPower,
        thermalState: { ProcessInfo.processInfo.thermalState },
        mouseLocation: { NSEvent.mouseLocation },
        nowNanoseconds: { DispatchTime.now().uptimeNanoseconds }
    )
}

private enum MetalBoostError: LocalizedError {
    case noDevice
    case noQueue
    case shaderCompilation(String)
    case noFunction
    case noBuffer

    var errorDescription: String? {
        switch self {
        case .noDevice:
            return "Metal is unavailable."
        case .noQueue:
            return "The Metal command queue could not be created."
        case .shaderCompilation(let message):
            return "The Metal shader could not be compiled: \(message)"
        case .noFunction:
            return "The Metal keep-alive function is missing."
        case .noBuffer:
            return "The Metal work buffer could not be allocated."
        }
    }
}

/// Keeps a few short command buffers queued instead of submitting one long
/// dispatch. The GPU can yield at command-buffer boundaries frequently, which
/// reduces the chance of blocking WindowServer for an entire 8.33 ms frame.
private final class MetalBoostEngine: BoostEngineControlling {
    private static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    kernel void dvfsKeepAlive(
        device float *values [[buffer(0)]],
        constant uint &iterations [[buffer(1)]],
        uint id [[thread_position_in_grid]])
    {
        float value = values[id];

        // A dependent recurrence prevents the compiler from removing the ALU
        // work. It intentionally mirrors the workload that improved the trace,
        // but each dispatch is much shorter.
        for (uint index = 0; index < iterations; ++index) {
            value = sin(value) * cos(value) + 0.001f;
        }

        values[id] = value;
    }
    """

    private let commandQueue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState
    private let buffer: MTLBuffer
    private let worker = DispatchQueue(
        label: "com.fredb.M5ScrollBoost.metal",
        qos: .userInitiated
    )

    private var active = false
    private var generation: UInt64 = 0
    private var strength: BoostStrength = .balanced
    private var inFlightCount = 0
    private var pacingTimer: DispatchSourceTimer?
    private var sampleTotalMilliseconds = 0.0
    private var sampleCount = 0
    private var sampleWindowStart = DispatchTime.now().uptimeNanoseconds
    private let telemetryIntervalNanoseconds: UInt64 = 750_000_000
    private var telemetryHandler: ((Double) -> Void)?

    init() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw MetalBoostError.noDevice
        }
        guard let queue = device.makeCommandQueue(maxCommandBufferCount: 8) else {
            throw MetalBoostError.noQueue
        }

        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: Self.shaderSource, options: nil)
        } catch {
            throw MetalBoostError.shaderCompilation(error.localizedDescription)
        }

        guard let function = library.makeFunction(name: "dvfsKeepAlive") else {
            throw MetalBoostError.noFunction
        }

        self.commandQueue = queue
        self.pipeline = try device.makeComputePipelineState(function: function)

        let elementCount = 16_384
        let byteCount = elementCount * MemoryLayout<Float>.stride
        guard let workBuffer = device.makeBuffer(length: byteCount, options: .storageModeShared) else {
            throw MetalBoostError.noBuffer
        }
        self.buffer = workBuffer

        let values = workBuffer.contents().bindMemory(to: Float.self, capacity: elementCount)
        for index in 0..<elementCount {
            values[index] = Float(index + 1) * 0.0001
        }
    }

    func setTelemetryHandler(_ handler: @escaping (Double) -> Void) {
        worker.async { [weak self] in
            self?.telemetryHandler = handler
        }
    }

    func start(strength requestedStrength: BoostStrength) {
        worker.async { [weak self] in
            guard let self else { return }
            let intervalChanged = self.strength.submitIntervalNanoseconds != requestedStrength.submitIntervalNanoseconds
            self.strength = requestedStrength

            if self.active {
                if intervalChanged {
                    self.startPacingTimer(token: self.generation)
                }
                return
            }

            self.active = true
            self.inFlightCount = 0
            self.resetTelemetryWindow()
            self.generation &+= 1
            let token = self.generation

            self.submit(token: token)
            self.startPacingTimer(token: token)
        }
    }

    func updateStrength(_ requestedStrength: BoostStrength) {
        worker.async { [weak self] in
            guard let self else { return }
            let intervalChanged = self.strength.submitIntervalNanoseconds != requestedStrength.submitIntervalNanoseconds
            self.strength = requestedStrength
            self.resetTelemetryWindow()

            if self.active && intervalChanged {
                self.startPacingTimer(token: self.generation)
            }
        }
    }

    func stop() {
        worker.async { [weak self] in
            guard let self, self.active else { return }
            self.active = false
            self.generation &+= 1
            self.inFlightCount = 0
            self.stopPacingTimer()
            self.resetTelemetryWindow()
        }
    }

    private func startPacingTimer(token: UInt64) {
        stopPacingTimer()
        let timer = DispatchSource.makeTimerSource(queue: worker)
        let intervalNs = strength.submitIntervalNanoseconds
        timer.schedule(
            deadline: .now() + .nanoseconds(Int(intervalNs)),
            repeating: .nanoseconds(Int(intervalNs)),
            leeway: .microseconds(500)
        )
        timer.setEventHandler { [weak self] in
            self?.submit(token: token)
        }
        pacingTimer = timer
        timer.resume()
    }

    private func stopPacingTimer() {
        pacingTimer?.setEventHandler {}
        pacingTimer?.cancel()
        pacingTimer = nil
    }

    private func resetTelemetryWindow() {
        sampleTotalMilliseconds = 0
        sampleCount = 0
        sampleWindowStart = DispatchTime.now().uptimeNanoseconds
    }

    private func submit(token: UInt64) {
        guard active, token == generation else { return }
        let currentStrength = strength
        // GPU が詰まっているときにコマンドバッファが際限なく積み上がるのを防ぐ。
        guard inFlightCount < currentStrength.queuedBufferCount else { return }

        autoreleasepool {
            guard let commandBuffer = commandQueue.makeCommandBuffer() else {
                return
            }

            if currentStrength.isBlit {
                guard let encoder = commandBuffer.makeBlitCommandEncoder() else {
                    return
                }
                encoder.fill(buffer: buffer, range: 0..<4, value: 0)
                encoder.endEncoding()
            } else {
                guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
                    return
                }

                var iterations = currentStrength.iterations

                encoder.setComputePipelineState(pipeline)
                encoder.setBuffer(buffer, offset: 0, index: 0)
                encoder.setBytes(
                    &iterations,
                    length: MemoryLayout<UInt32>.stride,
                    index: 1
                )

                let grid = MTLSize(width: currentStrength.threadCount, height: 1, depth: 1)
                let groupWidth = min(pipeline.maxTotalThreadsPerThreadgroup, 256)
                let group = MTLSize(width: groupWidth, height: 1, depth: 1)
                encoder.dispatchThreads(grid, threadsPerThreadgroup: group)
                encoder.endEncoding()
            }

            inFlightCount += 1
            commandBuffer.addCompletedHandler { [weak self] completedBuffer in
                guard let self else { return }
                let milliseconds = max(
                    0,
                    (completedBuffer.gpuEndTime - completedBuffer.gpuStartTime) * 1_000
                )

                self.worker.async { [weak self] in
                    self?.completed(token: token, milliseconds: milliseconds)
                }
            }

            commandBuffer.commit()
        }
    }

    private func completed(token: UInt64, milliseconds: Double) {
        guard active, token == generation else { return }
        inFlightCount = max(0, inFlightCount - 1)

        if milliseconds > 0 {
            sampleTotalMilliseconds += milliseconds
            sampleCount += 1

            let now = DispatchTime.now().uptimeNanoseconds
            if now &- sampleWindowStart >= telemetryIntervalNanoseconds {
                let average = sampleTotalMilliseconds / Double(sampleCount)
                sampleTotalMilliseconds = 0
                sampleCount = 0
                sampleWindowStart = now
                telemetryHandler?(average)
            }
        }
    }
}

final class BoostController: ObservableObject {
    static let appVersion = "v1.0"
    static let defaultBurstTailNanoseconds: UInt64 = 900_000_000
    /// 高ポーリングレート（1000Hz等）のマウス移動イベントで負荷が増えないよう、
    /// ブースト継続中の期限延長を最小 150ms 間隔に間引く。
    static let pointerExtendThrottleNanoseconds: UInt64 = 150_000_000

    @Published var mode: BoostMode {
        didSet {
            guard mode != oldValue else { return }
            if persistPreferences {
                UserDefaults.standard.set(mode.rawValue, forKey: "boostMode")
            }
            if installSystemObservers {
                updateEventMonitors()
            }
            reevaluate()
        }
    }

    @Published var strength: BoostStrength {
        didSet {
            guard strength != oldValue else { return }
            if persistPreferences {
                UserDefaults.standard.set(strength.rawValue, forKey: "boostStrength")
            }
            engine?.updateStrength(strength)
        }
    }

    @Published private(set) var isBoosting = false
    @Published private(set) var statusText = "Starting…"
    @Published private(set) var displayText = "Checking displays…"
    @Published private(set) var timingText = ""

    private let environment: BoostEnvironment
    private let persistPreferences: Bool
    private let installSystemObservers: Bool
    private let burstTailNanoseconds: UInt64

    private var engine: BoostEngineControlling?
    private var engineError: String?
    private var scrollMonitor: Any?
    private var pointerMonitor: Any?
    private var lastPointerExtendNanoseconds: UInt64 = 0
    private var burstTimer: DispatchSourceTimer?
    private var burstTimerScheduled = false
    private var burstDeadlineNanoseconds: UInt64 = 0
    private var refreshTimer: Timer?
    private var notificationTokens: [NSObjectProtocol] = []
    private var powerSourceRunLoopSource: CFRunLoopSource?

    // スクロールイベント経路での同期 IPC を避けるためのキャッシュ状態。
    private var cachedDisplays: [DisplayInfo] = []
    private var hasTargetDisplay = false
    private var isOnACPower = false
    private var thermalState: ProcessInfo.ThermalState = .nominal
    private var screensAreAwake = true

    convenience init() {
        let defaults = UserDefaults.standard
        let restoredMode = BoostMode.restored(from: defaults.string(forKey: "boostMode"))
        let restoredStrength = BoostStrength.restored(from: defaults.string(forKey: "boostStrength"))
        defaults.set(restoredMode.rawValue, forKey: "boostMode")
        defaults.set(restoredStrength.rawValue, forKey: "boostStrength")

        let createdEngine: BoostEngineControlling?
        let createdError: String?
        do {
            createdEngine = try MetalBoostEngine()
            createdError = nil
        } catch {
            createdEngine = nil
            createdError = error.localizedDescription
        }

        self.init(
            mode: restoredMode,
            strength: restoredStrength,
            engine: createdEngine,
            engineError: createdError,
            environment: .live,
            burstTailNanoseconds: Self.defaultBurstTailNanoseconds,
            persistPreferences: true,
            installSystemObservers: true
        )
    }

    init(
        mode: BoostMode,
        strength: BoostStrength,
        engine: BoostEngineControlling?,
        engineError: String?,
        environment: BoostEnvironment,
        burstTailNanoseconds: UInt64 = BoostController.defaultBurstTailNanoseconds,
        persistPreferences: Bool = false,
        installSystemObservers: Bool = false
    ) {
        self.mode = mode
        self.strength = strength
        self.engine = engine
        self.engineError = engineError
        self.environment = environment
        self.burstTailNanoseconds = burstTailNanoseconds
        self.persistPreferences = persistPreferences
        self.installSystemObservers = installSystemObservers

        engine?.setTelemetryHandler { [weak self] milliseconds in
            DispatchQueue.main.async { [weak self] in
                guard let self, self.isBoosting else { return }
                self.setTimingText(String(format: "Metal batch: %.2f ms average", milliseconds))
            }
        }

        if installSystemObservers {
            updateEventMonitors()
            installNotifications()
            installPowerSourceObserver()
            let timer = Timer.scheduledTimer(withTimeInterval: 2, repeats: true) { [weak self] _ in
                self?.reevaluate(periodic: true)
            }
            timer.tolerance = 0.2
            refreshTimer = timer
        }

        reevaluate()
    }

    deinit {
        removeEventMonitors()
        refreshTimer?.invalidate()
        if let burstTimer {
            burstTimer.setEventHandler {}
            burstTimer.cancel()
        }
        if let powerSourceRunLoopSource {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), powerSourceRunLoopSource, .commonModes)
            CFRunLoopSourceInvalidate(powerSourceRunLoopSource)
        }
        for token in notificationTokens {
            NotificationCenter.default.removeObserver(token)
            NSWorkspace.shared.notificationCenter.removeObserver(token)
        }
        engine?.stop()
    }

    func refreshNow() {
        reevaluate()
    }

    func openDisplaySettings() {
        guard let url = URL(string: "x-apple.systempreferences:com.apple.Displays-Settings.extension") else {
            return
        }
        NSWorkspace.shared.open(url)
    }

    func quit() {
        cancelBurstTimer()
        engine?.stop()
        NSApplication.shared.terminate(nil)
    }

    /// 現在のモードに必要なグローバル入力モニターだけを登録し、不要なフック負荷をゼロに保つ。
    private func updateEventMonitors() {
        removeEventMonitors()
        switch mode {
        case .off, .always:
            break
        case .onScroll:
            scrollMonitor = NSEvent.addGlobalMonitorForEvents(matching: .scrollWheel) { [weak self] event in
                guard let self, self.mode == .onScroll else { return }
                guard abs(event.scrollingDeltaX) + abs(event.scrollingDeltaY) > 0 else { return }
                self.handleScroll(at: self.environment.mouseLocation())
            }
        case .onActivity:
            scrollMonitor = NSEvent.addGlobalMonitorForEvents(matching: .scrollWheel) { [weak self] event in
                guard let self, self.mode == .onActivity else { return }
                guard abs(event.scrollingDeltaX) + abs(event.scrollingDeltaY) > 0 else { return }
                self.handlePointerActivity(at: self.environment.mouseLocation(), bypassThrottle: true)
            }
            let pointerMask: NSEvent.EventTypeMask = [
                .mouseMoved, .leftMouseDragged, .rightMouseDragged, .otherMouseDragged
            ]
            pointerMonitor = NSEvent.addGlobalMonitorForEvents(matching: pointerMask) { [weak self] _ in
                guard let self, self.mode == .onActivity else { return }
                let now = self.environment.nowNanoseconds()
                // ブースト稼働中は最小 150ms 間隔まで延長処理を間引き、1000Hz マウスでも負荷をほぼゼロにする。
                if self.isBoosting && now &- self.lastPointerExtendNanoseconds < Self.pointerExtendThrottleNanoseconds {
                    return
                }
                self.handlePointerActivity(at: self.environment.mouseLocation(), bypassThrottle: false, now: now)
            }
        }
    }

    private func removeEventMonitors() {
        if let scrollMonitor {
            NSEvent.removeMonitor(scrollMonitor)
            self.scrollMonitor = nil
        }
        if let pointerMonitor {
            NSEvent.removeMonitor(pointerMonitor)
            self.pointerMonitor = nil
        }
        lastPointerExtendNanoseconds = 0
    }

    private func installNotifications() {
        // ディスプレイ構成・モード・配置の変更を即時反映する。
        let screenToken = NotificationCenter.default.addObserver(
            forName: NSApplication.didChangeScreenParametersNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            self?.handleScreenParametersChange()
        }
        notificationTokens.append(screenToken)

        let thermalToken = NotificationCenter.default.addObserver(
            forName: ProcessInfo.thermalStateDidChangeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            self?.handleThermalStateChange()
        }
        notificationTokens.append(thermalToken)

        let workspaceCenter = NSWorkspace.shared.notificationCenter
        let sleepToken = workspaceCenter.addObserver(
            forName: NSWorkspace.screensDidSleepNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            self?.handleScreensDidSleep()
        }
        notificationTokens.append(sleepToken)

        let wakeToken = workspaceCenter.addObserver(
            forName: NSWorkspace.screensDidWakeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            self?.handleScreensDidWake()
        }
        notificationTokens.append(wakeToken)
    }

    private func installPowerSourceObserver() {
        // AC / バッテリー切替をメイン RunLoop で即時検知する。
        let context = Unmanaged.passUnretained(self).toOpaque()
        if let source = IOPSNotificationCreateRunLoopSource({ context in
            guard let context else { return }
            let controller = Unmanaged<BoostController>.fromOpaque(context).takeUnretainedValue()
            controller.handlePowerSourceChange()
        }, context)?.takeRetainedValue() {
            powerSourceRunLoopSource = source
            CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        }
    }

    func handleScroll(at point: NSPoint) {
        guard mode == .onScroll || mode == .onActivity else { return }
        if mode == .onActivity {
            handlePointerActivity(at: point, bypassThrottle: true)
            return
        }
        guard ensureCanBoostFromCache() else { return }

        guard let pointerDisplay = display(at: point, from: cachedDisplays), pointerDisplay.isTarget else {
            if !isBoosting {
                setStatusText("Ready — scroll on a high-refresh external display")
            }
            return
        }

        let now = environment.nowNanoseconds()
        burstDeadlineNanoseconds = now &+ burstTailNanoseconds

        if !isBoosting {
            startBoost(status: "Boosting while scrolling")
        }

        if !burstTimerScheduled {
            scheduleBurstTimer(for: burstDeadlineNanoseconds, now: now)
        }
    }

    /// 高リフレッシュレート外部ディスプレイ上でのスクロール・カーソル移動・ドラッグに応じてブーストを維持する。
    func handlePointerActivity(at point: NSPoint, bypassThrottle: Bool = false, now providedNow: UInt64? = nil) {
        guard mode == .onActivity else { return }
        let now = providedNow ?? environment.nowNanoseconds()
        if !bypassThrottle && isBoosting && now &- lastPointerExtendNanoseconds < Self.pointerExtendThrottleNanoseconds {
            return
        }
        guard ensureCanBoostFromCache() else { return }

        guard let pointerDisplay = display(at: point, from: cachedDisplays), pointerDisplay.isTarget else {
            if !isBoosting {
                setStatusText("Ready — move pointer on a high-refresh external display")
            }
            return
        }

        lastPointerExtendNanoseconds = now
        burstDeadlineNanoseconds = now &+ burstTailNanoseconds

        if !isBoosting {
            startBoost(status: "Boosting on pointer activity")
        }

        if !burstTimerScheduled {
            scheduleBurstTimer(for: burstDeadlineNanoseconds, now: now)
        }
    }

    func handleScreenParametersChange() {
        let displaysChanged = refreshDisplays()
        evaluateState(periodic: true, displaysChanged: displaysChanged)
    }

    func handlePowerSourceChange() {
        isOnACPower = environment.isUsingACPower()
        evaluateState(periodic: true)
    }

    func handleThermalStateChange() {
        thermalState = environment.thermalState()
        evaluateState(periodic: true)
    }

    func handleScreensDidSleep() {
        screensAreAwake = false
        cancelBurstTimer()
        stopBoost(status: "Paused while displays sleep")
    }

    func handleScreensDidWake() {
        screensAreAwake = true
        reevaluate()
    }

    private func reevaluate(periodic: Bool = false) {
        let displaysChanged = refreshEnvironmentSnapshot()
        evaluateState(periodic: periodic, displaysChanged: displaysChanged)
    }

    @discardableResult
    private func refreshEnvironmentSnapshot() -> Bool {
        let displaysChanged = refreshDisplays()
        isOnACPower = environment.isUsingACPower()
        thermalState = environment.thermalState()
        return displaysChanged
    }

    @discardableResult
    private func refreshDisplays() -> Bool {
        let displays = environment.displays()
        let changed = displays != cachedDisplays
        cachedDisplays = displays
        hasTargetDisplay = displays.contains(where: \.isTarget)
        updateDisplayText(from: displays)
        return changed
    }

    private func evaluateState(periodic: Bool, displaysChanged: Bool = false) {
        if let engineError {
            cancelBurstTimer()
            stopBoost(status: engineError)
            return
        }

        if mode == .off {
            cancelBurstTimer()
            stopBoost(status: "Off")
            return
        }

        guard ensureCanBoostFromCache() else { return }

        switch mode {
        case .off:
            break
        case .always:
            cancelBurstTimer()
            startBoost(status: "Boosting continuously")
        case .onScroll:
            if !periodic {
                cancelBurstTimer()
                stopBoost(status: "Ready — waiting for scrolling")
            } else if isBoosting {
                // 複数ディスプレイ環境でブースト中のディスプレイが対象外になった場合は即座に停止する。
                if displaysChanged {
                    let pointerIsTarget = display(at: environment.mouseLocation(), from: cachedDisplays)?.isTarget ?? false
                    if !pointerIsTarget {
                        cancelBurstTimer()
                        stopBoost(status: "Ready — scroll on a high-refresh external display")
                    }
                }
            } else {
                setStatusText("Ready — waiting for scrolling")
            }
        case .onActivity:
            if !periodic {
                cancelBurstTimer()
                stopBoost(status: "Ready — waiting for pointer activity")
            } else if isBoosting {
                if displaysChanged {
                    let pointerIsTarget = display(at: environment.mouseLocation(), from: cachedDisplays)?.isTarget ?? false
                    if !pointerIsTarget {
                        cancelBurstTimer()
                        stopBoost(status: "Ready — move pointer on a high-refresh external display")
                    }
                }
            } else {
                setStatusText("Ready — waiting for pointer activity")
            }
        }
    }

    private func ensureCanBoostFromCache() -> Bool {
        guard engineError == nil, engine != nil else {
            cancelBurstTimer()
            stopBoost(status: engineError ?? "Metal is unavailable.")
            return false
        }

        guard screensAreAwake else {
            cancelBurstTimer()
            stopBoost(status: "Paused while displays sleep")
            return false
        }

        guard isOnACPower else {
            cancelBurstTimer()
            stopBoost(status: "Paused while running on battery")
            return false
        }

        switch thermalState {
        case .serious, .critical:
            cancelBurstTimer()
            stopBoost(status: "Paused because of thermal pressure")
            return false
        case .nominal, .fair:
            break
        @unknown default:
            cancelBurstTimer()
            stopBoost(status: "Paused because thermal state is unknown")
            return false
        }

        guard hasTargetDisplay else {
            cancelBurstTimer()
            stopBoost(status: "No high-refresh external display detected")
            return false
        }

        return true
    }

    private func scheduleBurstTimer(for deadline: UInt64, now: UInt64) {
        let timer: DispatchSourceTimer
        if let existing = burstTimer {
            timer = existing
        } else {
            let created = DispatchSource.makeTimerSource(queue: .main)
            created.setEventHandler { [weak self] in
                self?.handleBurstTimerFired()
            }
            created.resume()
            burstTimer = created
            timer = created
        }

        let remainingNanoseconds = deadline > now ? (deadline - now) : 0
        let delay = min(remainingNanoseconds, UInt64(Int.max))
        burstTimerScheduled = true
        timer.schedule(
            deadline: .now() + .nanoseconds(Int(delay)),
            repeating: .never,
            leeway: .milliseconds(10)
        )
    }

    private func handleBurstTimerFired() {
        burstTimerScheduled = false
        guard (mode == .onScroll || mode == .onActivity), isBoosting else {
            burstDeadlineNanoseconds = 0
            return
        }

        let now = environment.nowNanoseconds()
        if now < burstDeadlineNanoseconds {
            // スクロールまたはカーソル移動の継続により終了期限が延長されているため、残り時間のみ再スケジュールする。
            scheduleBurstTimer(for: burstDeadlineNanoseconds, now: now)
            return
        }

        burstDeadlineNanoseconds = 0
        lastPointerExtendNanoseconds = 0
        let idleStatus = mode == .onActivity
            ? "Ready — waiting for pointer activity"
            : "Ready — waiting for scrolling"
        stopBoost(status: idleStatus)
    }

    private func cancelBurstTimer() {
        burstDeadlineNanoseconds = 0
        guard burstTimerScheduled else { return }
        burstTimerScheduled = false
        burstTimer?.schedule(deadline: .distantFuture)
    }

    private func startBoost(status: String) {
        guard engineError == nil, let engine else {
            cancelBurstTimer()
            stopBoost(status: engineError ?? "Metal is unavailable.")
            return
        }
        if !isBoosting {
            engine.start(strength: strength)
            setIsBoosting(true)
        }
        setStatusText(status)
    }

    private func stopBoost(status: String) {
        if isBoosting {
            engine?.stop()
            setIsBoosting(false)
        }
        setStatusText(status)
        setTimingText("")
    }

    private func setIsBoosting(_ value: Bool) {
        guard isBoosting != value else { return }
        isBoosting = value
    }

    private func setStatusText(_ value: String) {
        guard statusText != value else { return }
        statusText = value
    }

    private func setDisplayText(_ value: String) {
        guard displayText != value else { return }
        displayText = value
    }

    private func setTimingText(_ value: String) {
        guard timingText != value else { return }
        timingText = value
    }

    static func systemIsUsingACPower() -> Bool {
        // Studio Display XDR は通常ホストへ 140 W 給電する。この公開 IOKit API は
        // 外部電源アダプタ未接続時に nil を返す。
        IOPSCopyExternalPowerAdapterDetails()?.takeRetainedValue() != nil
    }

    static func systemDisplayInfos() -> [DisplayInfo] {
        NSScreen.screens.compactMap { screen in
            guard let number = screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber else {
                return nil
            }

            let displayID = CGDirectDisplayID(number.uint32Value)
            guard let displayMode = CGDisplayCopyDisplayMode(displayID) else { return nil }

            return DisplayInfo(
                id: displayID,
                frame: screen.frame,
                name: screen.localizedName,
                pixelWidth: displayMode.pixelWidth,
                pixelHeight: displayMode.pixelHeight,
                refreshRate: displayMode.refreshRate,
                isBuiltin: CGDisplayIsBuiltin(displayID) != 0
            )
        }
    }

    private func display(at point: NSPoint, from infos: [DisplayInfo]) -> DisplayInfo? {
        infos.first(where: { NSMouseInRect(point, $0.frame, false) })
    }

    private func updateDisplayText(from displays: [DisplayInfo]) {
        if let target = displays.first(where: \.isTarget) {
            setDisplayText(target.summary)
        } else {
            setDisplayText("No external 100+ Hz display detected")
        }
    }
}

private struct BoostMenu: View {
    @ObservedObject var controller: BoostController

    var body: some View {
        Text("M5 Scroll Boost \(BoostController.appVersion)").font(.caption).foregroundStyle(.secondary)
        Text(controller.displayText)
        Text(controller.statusText)
        if !controller.timingText.isEmpty {
            Text(controller.timingText)
        }

        Divider()

        Picker("Mode", selection: $controller.mode) {
            ForEach(BoostMode.allCases) { mode in
                Text(mode.label).tag(mode)
            }
        }

        Picker("Strength", selection: $controller.strength) {
            ForEach(BoostStrength.allCases) { strength in
                Text(strength.label).tag(strength)
            }
        }

        Divider()

        Button("Open Display Settings…") {
            controller.openDisplaySettings()
        }

        Button("Check Displays Again") {
            controller.refreshNow()
        }

        Divider()

        Button("Quit M5 Scroll Boost") {
            controller.quit()
        }
        .keyboardShortcut("q")
    }
}

@main
struct M5ScrollBoostApp: App {
    @StateObject private var controller = BoostController()

    var body: some Scene {
        MenuBarExtra {
            BoostMenu(controller: controller)
        } label: {
            Image(systemName: controller.isBoosting ? "bolt.fill" : "bolt")
        }
        .menuBarExtraStyle(.menu)
    }
}
