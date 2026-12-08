// Pure helpers for the places map (components/places/PlacesMap.vue).

import type { PlacesView } from "@/api";
import type { MapPoint } from "./markdown";

export type LatLon = [number, number];

/** South-west / north-east corners around everything drawn, or null when empty. */
export function bounds(points: LatLon[]): [LatLon, LatLon] | null {
  if (!points.length) return null;
  let [s, w] = points[0];
  let [n, e] = points[0];
  for (const [lat, lon] of points) {
    s = Math.min(s, lat);
    n = Math.max(n, lat);
    w = Math.min(w, lon);
    e = Math.max(e, lon);
  }
  return [
    [s, w],
    [n, e],
  ];
}

/** Heat cell opacity: square-root scale against the busiest cell, so short stops still show. */
export function heatOpacity(minutes: number, max: number): number {
  if (!(max > 0) || !(minutes > 0)) return 0;
  return 0.12 + 0.5 * Math.sqrt(Math.min(1, minutes / max));
}

export function formatDuration(seconds: number): string {
  const m = Math.round(seconds / 60);
  if (m < 60) return `${m} min`;
  const h = Math.floor(m / 60);
  return m % 60 ? `${h} h ${m % 60} min` : `${h} h`;
}

/** "3.4 km · 4800 steps · walking 1 h 30 min" — what the trace adds up to. */
export function totalsLine(t: PlacesView["totals"] | undefined): string {
  if (!t || !t.windows) return "";
  const parts: string[] = [];
  if (t.distance_m) parts.push(t.distance_m >= 1000 ? `${(t.distance_m / 1000).toFixed(1)} km` : `${t.distance_m} m`);
  if (t.steps) parts.push(`${t.steps} steps`);
  if (t.walking_s >= 60) parts.push(`walking ${formatDuration(t.walking_s)}`);
  if (t.vehicle_s >= 60) parts.push(`in a vehicle ${formatDuration(t.vehicle_s)}`);
  return parts.join(" · ");
}

export interface Pin {
  lat: number;
  lon: number;
  label: string;
  kind: "parking" | "place";
  detail: string;
}

/** The block's own points; the marks from the server only when the block names none. */
export function pins(points: MapPoint[] | undefined, view: PlacesView | null): Pin[] {
  if (points?.length) {
    return points.map((p) => ({
      lat: p.lat,
      lon: p.lon,
      label: p.label || (p.kind === "parking" ? "Parking" : "Place"),
      kind: p.kind === "parking" ? "parking" : "place",
      detail: "",
    }));
  }
  return (view?.marks ?? []).map((m) => ({
    lat: m.lat,
    lon: m.lon,
    label: m.label,
    kind: m.kind,
    detail: [m.address, m.auto ? "detected" : "", new Date(m.ts).toLocaleString()].filter(Boolean).join(" · "),
  }));
}
