// The Deck's spectrum analyser. Routing an element through Web Audio is for
// good, and a suspended context silences it, so this is only done where that
// does not happen (a desktop pointer) and only for same-origin audio (a
// cross-origin source would come out as silence).
interface Tap {
  ctx: AudioContext;
  analyser: AnalyserNode;
}

const taps = new WeakMap<HTMLMediaElement, Tap>();

export function canAnalyse(audio: HTMLMediaElement): boolean {
  if (typeof AudioContext === "undefined" || typeof matchMedia === "undefined") return false;
  if (!matchMedia("(pointer: fine) and (min-width: 1024px)").matches) return false;
  const src = audio.currentSrc || audio.src;
  return !!src && (src.startsWith(location.origin) || src.startsWith("data:") || src.startsWith("blob:"));
}

export function analyserFor(audio: HTMLMediaElement): AnalyserNode | null {
  let tap = taps.get(audio);
  if (!tap) {
    if (!canAnalyse(audio)) return null;
    try {
      const ctx = new AudioContext();
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 128;
      analyser.smoothingTimeConstant = 0.75;
      ctx.createMediaElementSource(audio).connect(analyser);
      analyser.connect(ctx.destination);
      tap = { ctx, analyser };
      taps.set(audio, tap);
      const resume = (): void => void ctx.resume();
      audio.addEventListener("play", resume);
      document.addEventListener("visibilitychange", resume);
    } catch {
      return null;
    }
  }
  if (tap.ctx.state === "suspended") void tap.ctx.resume();
  return tap.analyser;
}
