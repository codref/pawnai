// The title "decrypts" once when it appears.
import { ref, watch, type Ref } from "vue";

const GLYPHS = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789#$%&/<>*";

export function useDecrypt(source: Ref<string>): Ref<string> {
  const shown = ref("");
  let timer: ReturnType<typeof setInterval> | undefined;
  watch(
    source,
    (text) => {
      clearInterval(timer);
      const still = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
      if (still || !text) {
        shown.value = text;
        return;
      }
      let step = 0;
      timer = setInterval(() => {
        step += 1;
        const done = Math.floor((step / 18) * text.length);
        shown.value =
          text.slice(0, done) +
          [...text.slice(done)]
            .map((c) => (c === " " ? " " : GLYPHS[Math.floor(Math.random() * GLYPHS.length)]))
            .join("");
        if (done >= text.length) clearInterval(timer);
      }, 35);
    },
    { immediate: true },
  );
  return shown;
}
