// Labels for the model catalog: which server runs a provider's models.
import type { ModelChoice, ModelProvider } from "@/api";

const BACKENDS: Record<string, string> = { sallama: "Sallama", ollama: "Ollama" };

/** "Sallama" when that is what answers, else the provider's name in pawnai.yaml. */
export function providerLabel(id: string, providers: ModelProvider[] | undefined): string {
  const backend = providers?.find((p) => p.id === id)?.backend;
  return (backend && BACKENDS[backend]) || id;
}

export function isSallama(id: string, providers: ModelProvider[] | undefined): boolean {
  return providers?.find((p) => p.id === id)?.backend === "sallama";
}

/** "25.2B · Q4_K_M · 32k context · 18.7 GB" from what the server reported. */
export function modelDetails(m: ModelChoice): string {
  const d = m.details;
  if (!d) return "";
  return [
    d.parameter_size,
    d.quantization,
    d.context_window && `${Math.round(d.context_window / 1024)}k context`,
    d.size && `${(d.size / 1e9).toFixed(1)} GB`,
  ]
    .filter(Boolean)
    .join(" · ");
}

/** Models a picker offers: not hidden, and present on their server. */
export function pickable(models: ModelChoice[]): ModelChoice[] {
  return models.filter((m) => !m.hidden && !m.missing);
}
