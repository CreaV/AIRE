/** Full-duplex WebSocket + AudioWorklet streaming engine with hardware AEC & instant flush. */

export type ServerEvent = Record<string, any>;

export interface DuplexCallbacks {
  onEvent: (ev: ServerEvent) => void;
  onMicLevel: (rms: number) => void;
  onSpeakerLevel: (rms: number) => void;
  onConnectionChange: (connected: boolean) => void;
  onCallStateChange?: (active: boolean) => void;
  onError: (msg: string) => void;
}

export class DuplexAudioEngine {
  private ws: WebSocket | null = null;
  private connectPromise: Promise<void> | null = null;
  private rejectConnect: ((err: Error) => void) | null = null;
  private pendingInit: { conversationId?: string; personaId?: string; voiceEnabled: boolean } | null = null;

  private audioCtx: AudioContext | null = null;
  private audioInitPromise: Promise<void> | null = null;
  private audioGen = 0;
  private micStream: MediaStream | null = null;
  private micSourceNode: MediaStreamAudioSourceNode | null = null;
  private captureNode: AudioWorkletNode | null = null;
  private zeroGainNode: GainNode | null = null;
  private playbackNode: AudioWorkletNode | null = null;

  private callbacks: DuplexCallbacks;
  private callActive = false;
  private muted = false;
  private sourceSampleRate = 24000;
  private pendingAudio: Array<{ turnId: number; buffer: ArrayBuffer }> = [];

  constructor(callbacks: DuplexCallbacks) {
    this.callbacks = callbacks;
  }

  get isConnected(): boolean {
    return this.ws !== null && this.ws.readyState === WebSocket.OPEN;
  }

  get isCallActive(): boolean {
    return this.callActive;
  }

  private sendPendingInit(): void {
    if (!this.pendingInit) return;
    this.sendJson({
      type: "session.init",
      conversation_id: this.pendingInit.conversationId,
      persona_id: this.pendingInit.personaId,
      voice_enabled: this.pendingInit.voiceEnabled,
    });
  }

  async connect(conversationId?: string, personaId?: string, voiceEnabled = true): Promise<void> {
    this.pendingInit = { conversationId, personaId, voiceEnabled };

    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.sendPendingInit();
      return;
    }

    if (this.connectPromise) {
      return this.connectPromise;
    }

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/ws/voice`;

    const promise = new Promise<void>((resolve, reject) => {
      let settled = false;
      const sock = new WebSocket(wsUrl);
      sock.binaryType = "arraybuffer";
      this.ws = sock;

      const finishReject = (err: Error) => {
        if (!settled) {
          settled = true;
          this.rejectConnect = null;
          this.connectPromise = null;
          reject(err);
        }
      };

      this.rejectConnect = finishReject;

      sock.onopen = () => {
        if (this.ws !== sock) {
          try {
            sock.close();
          } catch {
            // ignore
          }
          finishReject(new Error("WebSocket superseded"));
          return;
        }
        settled = true;
        this.rejectConnect = null;
        this.connectPromise = null;
        this.callbacks.onConnectionChange(true);
        this.sendPendingInit();
        resolve();
      };

      sock.onerror = () => {
        if (this.ws !== sock) return;
        this.callbacks.onError("WebSocket 连接失败，请确认后端服务运行中");
        finishReject(new Error("WebSocket error"));
      };

      sock.onclose = () => {
        if (this.ws !== sock) return;
        this.ws = null;
        this.connectPromise = null;
        this.rejectConnect = null;
        if (!settled) {
          settled = true;
          reject(new Error("WebSocket 连接在建立前关闭"));
        }
        if (this.callActive) {
          this.stopVoiceCall();
        }
        this.callbacks.onConnectionChange(false);
      };

      sock.onmessage = (ev) => {
        if (this.ws !== sock) return;
        if (ev.data instanceof ArrayBuffer) {
          this.handleBinaryAudio(ev.data);
          return;
        }
        try {
          const data = JSON.parse(ev.data);
          if (data.type === "audio.flush") {
            this.pendingAudio = [];
            if (this.playbackNode) {
              this.playbackNode.port.postMessage({ type: "flush", turnId: data.turn_id });
            }
          } else if (data.type === "session.ready" && data.sample_rate) {
            this.sourceSampleRate = Number(data.sample_rate) || 24000;
            if (this.playbackNode) {
              this.playbackNode.port.postMessage({ type: "config", sampleRate: this.sourceSampleRate });
            }
          } else if (data.type === "assistant.done" && this.playbackNode) {
            this.playbackNode.port.postMessage({ type: "turn_done" });
          }
          this.callbacks.onEvent(data);
        } catch {
          // ignore malformed frames
        }
      };
    });

    this.connectPromise = promise;
    return promise;
  }

  private async ensureAudioContext(): Promise<void> {
    if (!this.audioCtx || !this.playbackNode) {
      if (!this.audioInitPromise) {
        const gen = this.audioGen;
        this.audioInitPromise = (async () => {
          const ctx = new AudioContext({ latencyHint: "interactive" });
          try {
            await ctx.audioWorklet.addModule("/worklets/duplex-audio-worklet.js?v=5");
            if (this.audioGen !== gen) {
              ctx.close().catch(() => {});
              return;
            }
            const node = new AudioWorkletNode(ctx, "pcm-playback-processor", {
              numberOfInputs: 0,
              numberOfOutputs: 1,
              outputChannelCount: [2],
            });
            node.connect(ctx.destination);
            node.port.postMessage({ type: "config", sampleRate: this.sourceSampleRate });
            node.port.onmessage = (ev) => {
              if (ev.data?.type === "level") {
                this.callbacks.onSpeakerLevel(ev.data.rms);
              } else if (ev.data?.type === "playback_state") {
                this.sendJson({
                  type: "audio.playback_state",
                  playing: Boolean(ev.data.playing),
                  turn_id: Number(ev.data.turnId || 0),
                });
              }
            };
            this.audioCtx = ctx;
            this.playbackNode = node;
            if (this.pendingAudio.length > 0) {
              const queued = this.pendingAudio;
              this.pendingAudio = [];
              for (const item of queued) {
                node.port.postMessage(
                  { type: "audio", turnId: item.turnId, buffer: item.buffer },
                  [item.buffer]
                );
              }
            }
          } catch (err) {
            ctx.close().catch(() => {});
            throw err;
          } finally {
            this.audioInitPromise = null;
          }
        })();
      }
      await this.audioInitPromise;
    }
    if (this.audioCtx && this.audioCtx.state !== "running") {
      await this.audioCtx.resume();
    }
  }

  async ensurePlaybackReady(): Promise<void> {
    await this.ensureAudioContext();
  }

  async listAudioInputs(): Promise<MediaDeviceInfo[]> {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
      return [];
    }
    const all = await navigator.mediaDevices.enumerateDevices();
    return all.filter((d) => d.kind === "audioinput");
  }

  private async acquireMicStream(deviceId?: string): Promise<MediaStream> {
    const attempts: MediaStreamConstraints[] = [];
    if (deviceId) {
      attempts.push({
        audio: {
          deviceId: { ideal: deviceId },
          echoCancellation: { ideal: true },
          noiseSuppression: { ideal: true },
          autoGainControl: { ideal: true },
        },
      });
      attempts.push({ audio: { deviceId: { exact: deviceId } } });
    }
    attempts.push({
      audio: {
        echoCancellation: { ideal: true },
        noiseSuppression: { ideal: true },
        autoGainControl: { ideal: true },
      },
    });
    attempts.push({ audio: true });

    let lastErr: any = null;
    for (const constraints of attempts) {
      try {
        return await navigator.mediaDevices.getUserMedia(constraints);
      } catch (err: any) {
        lastErr = err;
        if (err?.name === "NotAllowedError" || err?.name === "SecurityError") {
          throw new Error("浏览器拒绝了麦克风权限：请在浏览器地址栏左侧允许麦克风，并检查 macOS「系统设置 → 隐私与安全性 → 麦克风」。");
        }
      }
    }

    // Try explicitly picking any enumerated audioinput device
    const inputs = await this.listAudioInputs();
    for (const dev of inputs) {
      if (!dev.deviceId) continue;
      try {
        return await navigator.mediaDevices.getUserMedia({ audio: { deviceId: { exact: dev.deviceId } } });
      } catch (err: any) {
        lastErr = err;
      }
    }

    if (inputs.length === 0) {
      throw new Error(
        "当前浏览器未检测到任何麦克风设备 (NotFoundError)。" +
          "如果你是在远程无麦主机桌面打开的浏览器，请在本地终端运行 ./connect.sh 转发端口后用本机浏览器访问 http://localhost:8000；" +
          "若已在 Mac 打开，请检查 macOS「系统设置 → 声音 → 输入」与「隐私与安全性 → 麦克风」。"
      );
    }
    throw new Error(
      `麦克风初始化失败 (${lastErr?.name || "Error"}: ${lastErr?.message || "Requested device not found"})。请尝试在顶部下拉框切换其他麦克风设备。`
    );
  }

  async startVoiceCall(deviceId?: string): Promise<void> {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("浏览器未开放麦克风 API：请通过 HTTPS (Tailscale) 或 http://localhost:8000 (SSH 转发) 访问。");
    }
    if (this.callActive || this.micStream) {
      this.stopVoiceCall();
    }
    const stream = await this.acquireMicStream(deviceId);
    this.micStream = stream;
    try {
      await this.ensureAudioContext();
      if (!this.audioCtx) {
        throw new Error("音频引擎已关闭，请重试");
      }
      const src = this.audioCtx.createMediaStreamSource(stream);
      const capture = new AudioWorkletNode(this.audioCtx, "pcm-capture-processor");
      capture.port.onmessage = (ev) => {
        if (ev.data?.type === "pcm") {
          this.callbacks.onMicLevel(ev.data.rms);
          if (this.ws && this.ws.readyState === WebSocket.OPEN && this.callActive && !this.muted) {
            this.ws.send(ev.data.buffer);
          }
        }
      };
      // Connect to a muted gain node so AudioWorklet stays alive without mic loopback echo
      const zeroGain = this.audioCtx.createGain();
      zeroGain.gain.value = 0;
      src.connect(capture);
      capture.connect(zeroGain);
      zeroGain.connect(this.audioCtx.destination);
      this.micSourceNode = src;
      this.captureNode = capture;
      this.zeroGainNode = zeroGain;
      this.callActive = true;
      this.muted = false;
      this.callbacks.onCallStateChange?.(true);
    } catch (err) {
      this.stopVoiceCall();
      throw err;
    }
  }

  stopVoiceCall(): void {
    const wasActive = this.callActive;
    this.callActive = false;
    this.muted = false;
    if (this.micSourceNode) {
      try {
        this.micSourceNode.disconnect();
      } catch {
        // ignore
      }
      this.micSourceNode = null;
    }
    if (this.captureNode) {
      this.captureNode.port.onmessage = null;
      try {
        this.captureNode.disconnect();
      } catch {
        // ignore
      }
      this.captureNode = null;
    }
    if (this.zeroGainNode) {
      try {
        this.zeroGainNode.disconnect();
      } catch {
        // ignore
      }
      this.zeroGainNode = null;
    }
    if (this.micStream) {
      this.micStream.getTracks().forEach((t) => t.stop());
      this.micStream = null;
    }
    this.callbacks.onMicLevel(0);
    if (wasActive) {
      this.callbacks.onCallStateChange?.(false);
    }
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    if (this.captureNode) {
      this.captureNode.port.postMessage({ type: "mute", muted });
    }
    if (muted) this.callbacks.onMicLevel(0);
  }

  flushPlayback(turnId?: number): void {
    this.pendingAudio = [];
    if (this.playbackNode) {
      this.playbackNode.port.postMessage({ type: "flush", turnId });
    }
  }

  sendJson(payload: Record<string, any>): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(payload));
    }
  }

  private handleBinaryAudio(buf: ArrayBuffer): void {
    if (buf.byteLength <= 4) return;
    const view = new DataView(buf);
    const turnId = view.getUint32(0, true);
    const pcmSlice = buf.slice(4);
    if (this.playbackNode) {
      if (this.audioCtx && this.audioCtx.state !== "running") {
        this.audioCtx.resume().catch(() => {});
      }
      this.playbackNode.port.postMessage({ type: "audio", turnId, buffer: pcmSlice }, [pcmSlice]);
    } else {
      if (this.pendingAudio.length < 200) {
        this.pendingAudio.push({ turnId, buffer: pcmSlice });
      }
      this.ensureAudioContext().catch(() => {});
    }
  }

  disconnect(): void {
    this.audioGen++;
    this.stopVoiceCall();
    this.pendingAudio = [];
    if (this.playbackNode) {
      this.playbackNode.port.onmessage = null;
      try {
        this.playbackNode.disconnect();
      } catch {
        // ignore
      }
      this.playbackNode = null;
    }
    if (this.audioCtx) {
      this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }
    this.audioInitPromise = null;
    if (this.rejectConnect) {
      const rej = this.rejectConnect;
      this.rejectConnect = null;
      rej(new Error("WebSocket disconnected"));
    }
    this.connectPromise = null;
    if (this.ws) {
      const sock = this.ws;
      this.ws = null;
      try {
        sock.close();
      } catch {
        // ignore
      }
    }
    this.callbacks.onSpeakerLevel(0);
  }
}
