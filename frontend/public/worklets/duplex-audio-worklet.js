/**
 * Full-Duplex AudioWorklet Processors:
 * 1) pcm-capture-processor: Downsamples mic stream -> 16kHz mono Int16 (512-sample / 32ms frames)
 * 2) pcm-playback-processor: Large 180s ring-buffered 24kHz mono Int16 player with
 *    60ms jitter prebuffer, odd-byte guard, and <5ms instant flush on Jev YIELD.
 */

class PcmCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.ratio = sampleRate / this.targetRate;
    this.phase = 0;
    this.frameSize = 512; // 32ms at 16kHz (matches Silero VAD window)
    this.outBuf = new Int16Array(this.frameSize);
    this.outIdx = 0;
    this.muted = false;
    this.port.onmessage = (ev) => {
      if (ev.data && ev.data.type === "mute") {
        this.muted = Boolean(ev.data.muted);
        if (this.muted) {
          this.outIdx = 0;
          this.phase = 0;
        }
      }
    };
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) {
      return true;
    }
    const chan = input[0];
    if (this.muted) {
      this.outIdx = 0;
      this.phase = 0;
      return true;
    }
    let idx = this.phase;
    while (idx < chan.length) {
      const i0 = Math.floor(idx);
      const i1 = Math.min(i0 + 1, chan.length - 1);
      const frac = idx - i0;
      const sample = chan[i0] + (chan[i1] - chan[i0]) * frac;
      const clamped = Math.max(-1, Math.min(1, sample));
      this.outBuf[this.outIdx++] = clamped < 0 ? clamped * 32768 : clamped * 32767;
      if (this.outIdx >= this.frameSize) {
        let sumSq = 0;
        for (let k = 0; k < this.frameSize; k++) {
          const f = this.outBuf[k] / 32768;
          sumSq += f * f;
        }
        const rms = Math.sqrt(sumSq / this.frameSize);
        const copy = this.outBuf.slice(0);
        this.port.postMessage({ type: "pcm", buffer: copy.buffer, rms }, [copy.buffer]);
        this.outIdx = 0;
      }
      idx += this.ratio;
    }
    this.phase = idx - chan.length;
    return true;
  }
}

class PcmPlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.sourceRate = 24000;
    this.ratio = this.sourceRate / sampleRate;
    // 180 seconds ring buffer at 24kHz (~17.2 MB): TTS runs at ~12x real-time,
    // so long replies push 20-60s of PCM in 2-5s without EVER overflowing or skipping!
    this.cap = 24000 * 180;
    this.ring = new Float32Array(this.cap);
    this.readPos = 0;
    this.writePos = 0;
    this.available = 0;
    this.frac = 0;
    this.activeTurnId = 0;
    this.rmsTick = 0;
    this.isPlaying = false;
    // Small 60ms jitter prebuffer (1440 samples @ 24kHz) on idle -> playing transition
    this.prebufferSamples = 1440;
    this.primed = false;
    this.turnDone = false;
    this.waitQuanta = 0;
    this.underrunQuanta = 0;
    // ~250ms underrun tolerance for brief inter-chunk jitter or short notices without turn_done
    this.underrunLimit = Math.max(40, Math.round((sampleRate / 128) * 0.25));

    this.port.onmessage = (ev) => {
      const msg = ev.data;
      if (!msg) return;
      if (msg.type === "flush") {
        // Instantaneous buffer wipe on TurnGate YIELD barge-in!
        const flushedTurnId = this.activeTurnId;
        this.readPos = 0;
        this.writePos = 0;
        this.available = 0;
        this.frac = 0;
        this.primed = false;
        this.turnDone = false;
        this.waitQuanta = 0;
        this.underrunQuanta = 0;
        this.activeTurnId =
          typeof msg.turnId === "number"
            ? Math.max(this.activeTurnId, msg.turnId)
            : this.activeTurnId + 1;
        if (this.isPlaying) {
          this.isPlaying = false;
          this.port.postMessage({ type: "playback_state", playing: false, turnId: flushedTurnId });
        }
        return;
      }
      if (msg.type === "turn_done") {
        // Mark turn complete so remaining samples drain down to 0 cleanly
        this.turnDone = true;
        if (this.available > 0) {
          this.primed = true;
          this.waitQuanta = 0;
        }
        return;
      }
      if (msg.type === "config" && typeof msg.sampleRate === "number" && msg.sampleRate > 0) {
        this.sourceRate = msg.sampleRate;
        this.ratio = this.sourceRate / sampleRate;
        this.prebufferSamples = Math.max(256, Math.round(this.sourceRate * 0.06));
        return;
      }
      if (msg.type === "audio" && msg.buffer) {
        if (typeof msg.turnId === "number" && msg.turnId < this.activeTurnId) {
          return; // Drop stale packet from interrupted turn
        }
        if (typeof msg.turnId === "number" && msg.turnId > this.activeTurnId) {
          this.activeTurnId = msg.turnId;
          this.turnDone = false;
          this.underrunQuanta = 0;
        } else {
          this.turnDone = false;
          this.underrunQuanta = 0;
        }
        // Guard against any odd byteLength so Int16Array never throws RangeError
        const validBytes = msg.buffer.byteLength - (msg.buffer.byteLength % 2);
        if (validBytes <= 0) return;
        const pcm16 = new Int16Array(msg.buffer, 0, validBytes >> 1);
        for (let i = 0; i < pcm16.length; i++) {
          if (this.available >= this.cap - 1) {
            // Never overwrite readPos (currently playing audio); drop excess tail instead
            break;
          }
          this.ring[this.writePos] = pcm16[i] / 32768;
          this.writePos = (this.writePos + 1) % this.cap;
          this.available++;
        }
        if (!this.primed && this.available >= this.prebufferSamples) {
          this.primed = true;
          this.waitQuanta = 0;
        }
      }
    };
  }

  process(_inputs, outputs) {
    const output = outputs[0];
    if (!output || !output[0]) return true;
    const out = output[0];
    let sumSq = 0;
    let renderedSamples = false;

    // Watchdog: if some audio arrived (<60ms) and waited ~80ms, start playing anyway
    if (!this.primed && this.available > 0) {
      this.waitQuanta++;
      if (this.waitQuanta >= 30) {
        this.primed = true;
        this.waitQuanta = 0;
      }
    }

    const minPlayable = this.turnDone ? 1 : 2;

    if (this.primed && this.available >= minPlayable) {
      this.underrunQuanta = 0;
      for (let i = 0; i < out.length; i++) {
        if (this.available >= minPlayable) {
          const idx0 = this.readPos;
          const idx1 = this.available > 1 ? (this.readPos + 1) % this.cap : idx0;
          const val = this.ring[idx0] + (this.ring[idx1] - this.ring[idx0]) * this.frac;
          out[i] = val;
          sumSq += val * val;
          renderedSamples = true;
          this.frac += this.ratio;
          const step = Math.floor(this.frac);
          if (step > 0) {
            const advance = Math.min(step, this.available);
            this.readPos = (this.readPos + advance) % this.cap;
            this.available -= advance;
            this.frac -= step;
          }
        } else {
          out[i] = 0;
        }
      }
      if (this.turnDone && this.available === 0) {
        this.primed = false;
        this.turnDone = false;
        this.frac = 0;
        this.waitQuanta = 0;
        this.underrunQuanta = 0;
      }
    } else {
      out.fill(0);
      if (this.turnDone && this.available === 0) {
        this.primed = false;
        this.turnDone = false;
        this.frac = 0;
        this.waitQuanta = 0;
        this.underrunQuanta = 0;
      } else if (this.primed && !this.turnDone) {
        this.underrunQuanta++;
        if (this.underrunQuanta >= this.underrunLimit) {
          // Drain any residual 1-sample tail and mark natural end (e.g. short notice)
          this.readPos = this.writePos;
          this.available = 0;
          this.primed = false;
          this.frac = 0;
          this.waitQuanta = 0;
          this.underrunQuanta = 0;
        }
      }
    }

    // Mirror to stereo if 2 channels exist
    if (output.length > 1) {
      output[1].set(out);
    }

    if (!this.isPlaying && renderedSamples && this.primed) {
      this.isPlaying = true;
      this.port.postMessage({ type: "playback_state", playing: true, turnId: this.activeTurnId });
    } else if (this.isPlaying && !this.primed && this.available === 0) {
      this.isPlaying = false;
      this.port.postMessage({ type: "playback_state", playing: false, turnId: this.activeTurnId });
    }

    this.rmsTick++;
    if (this.rmsTick >= 4) {
      this.rmsTick = 0;
      const rms = Math.sqrt(sumSq / out.length);
      this.port.postMessage({ type: "level", rms, buffered: this.available });
    }
    return true;
  }
}

registerProcessor("pcm-capture-processor", PcmCaptureProcessor);
registerProcessor("pcm-playback-processor", PcmPlaybackProcessor);
