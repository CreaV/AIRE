/** Full-duplex WebSocket + AudioWorklet streaming engine with hardware AEC & instant flush. */

export type ServerEvent = Record<string, any>;

export interface DuplexCallbacks {
  onEvent: (ev: ServerEvent) => void;
  onMicLevel: (rms: number) => void;
  onSpeakerLevel: (rms: number) => void;
  onConnectionChange: (connected: boolean) => void;
  onError: (msg: string) => void;
}

export class DuplexAudioEngine {
  private ws: WebSocket | null = null;
  private audioCtx: AudioContext | null = null;
  private micStream: MediaStream | null = null;
  private captureNode: AudioWorkletNode | null = null;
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

  async connect(conversationId?: string, personaId?: string, voiceEnabled = true): Promise<void> {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.sendJson({
        type: "session.init",
        conversation_id: conversationId,
        persona_id: personaId,
        voice_enabled: voiceEnabled,
      });
      return;
    }

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/ws/voice`;
    await new Promise<void>((resolve, reject) => {
      const sock = new WebSocket(wsUrl);
      sock.binaryType = "arraybuffer";
      this.ws = sock;

      sock.onopen = () => {
        this.callbacks.onConnectionChange(true);
        this.sendJson({
          type: "session.init",
          conversation_id: conversationId,
          persona_id: personaId,
          voice_enabled: voiceEnabled,
        });
        resolve();
      };

      sock.onerror = () => {
        this.callbacks.onError("WebSocket 连接失败，请确认后端服务运行中");
        reject(new Error("WebSocket error"));
      };

      sock.onclose = () => {
        this.callbacks.onConnectionChange(false);
        this.ws = null;
      };

      sock.onmessage = (ev) => {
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
  }

  private async ensureAudioContext(): Promise<void> {
    if (!this.audioCtx) {
      this.audioCtx = new AudioContext({ latencyHint: "interactive" });
      await this.audioCtx.audioWorklet.addModule("/worklets/duplex-audio-worklet.js?v=4");
      this.playbackNode = new AudioWorkletNode(this.audioCtx, "pcm-playback-processor", {
        numberOfInputs: 0,
        numberOfOutputs: 1,
        outputChannelCount: [2],
      });
      this.playbackNode.connect(this.audioCtx.destination);
      this.playbackNode.port.postMessage({ type: "config", sampleRate: this.sourceSampleRate });
      this.playbackNode.port.onmessage = (ev) => {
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
      if (this.pendingAudio.length > 0) {
        const queued = this.pendingAudio;
        this.pendingAudio = [];
        for (const item of queued) {
          this.playbackNode.port.postMessage(
            { type: "audio", turnId: item.turnId, buffer: item.buffer },
            [item.buffer]
          );
        }
      }
    }
    if (this.audioCtx.state === "suspended") {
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
    this.micStream = await this.acquireMicStream(deviceId);
    await this.ensureAudioContext();
    const src = this.audioCtx!.createMediaStreamSource(this.micStream);
    this.captureNode = new AudioWorkletNode(this.audioCtx!, "pcm-capture-processor");
    this.captureNode.port.onmessage = (ev) => {
      if (ev.data?.type === "pcm") {
        this.callbacks.onMicLevel(ev.data.rms);
        if (this.ws && this.ws.readyState === WebSocket.OPEN && this.callActive && !this.muted) {
          this.ws.send(ev.data.buffer);
        }
      }
    };
    // Connect to a muted gain node so AudioWorklet stays alive without mic loopback echo
    const zeroGain = this.audioCtx!.createGain();
    zeroGain.gain.value = 0;
    src.connect(this.captureNode);
    this.captureNode.connect(zeroGain);
    zeroGain.connect(this.audioCtx!.destination);
    this.callActive = true;
    this.muted = false;
  }

  stopVoiceCall(): void {
    this.callActive = false;
    if (this.captureNode) {
      this.captureNode.disconnect();
      this.captureNode = null;
    }
    if (this.micStream) {
      this.micStream.getTracks().forEach((t) => t.stop());
      this.micStream = null;
    }
    this.callbacks.onMicLevel(0);
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    if (this.captureNode) {
      this.captureNode.port.postMessage({ type: "mute", muted });
    }
    if (muted) this.callbacks.onMicLevel(0);
  }

  flushPlayback(turnId?: number): void {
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
      this.playbackNode.port.postMessage({ type: "audio", turnId, buffer: pcmSlice }, [pcmSlice]);
    } else if (this.pendingAudio.length < 200) {
      this.pendingAudio.push({ turnId, buffer: pcmSlice });
    }
  }

  disconnect(): void {
    this.stopVoiceCall();
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }
}
