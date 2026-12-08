<script setup lang="ts">
// A Leaflet map of a phone's places: movement path, time-spent heat cells and
// pins (parking spots, named places). Used by `map` pawn-blocks in answers and
// by the phone's page. Tiles come from the server (devices.map_tile_url).
import "leaflet/dist/leaflet.css";
import L from "leaflet";
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from "vue";
import { api, type PlacesView } from "@/api";
import type { MapPoint } from "@/lib/markdown";
import { bounds, heatOpacity, pins, totalsLine, type LatLon } from "@/lib/places";

const DEFAULT_TILES = { url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png", attribution: "© OpenStreetMap contributors" };

const props = withDefaults(
  defineProps<{
    device?: string;
    from?: string | null;
    to?: string | null;
    points?: MapPoint[];
    title?: string;
    height?: string;
    /** Fetch marks even without a range (the phone page wants the latest ones). */
    marks?: boolean;
  }>(),
  { device: "", from: null, to: null, points: () => [], title: "", height: "280px", marks: false },
);

const el = ref<HTMLDivElement | null>(null);
const map = shallowRef<L.Map | null>(null);
const view = shallowRef<PlacesView | null>(null);
const error = ref("");
const loading = ref(false);
let layers: L.LayerGroup | null = null;
let tiles: L.TileLayer | null = null;
let fitted: LatLon[] = [];
let userMoved = false;

const summary = computed(() => totalsLine(view.value?.totals));
const empty = computed(
  () => !loading.value && !error.value && !pins(props.points, view.value).length && !view.value?.path.length,
);

async function load(): Promise<void> {
  error.value = "";
  if (!props.device || (!props.from && props.points.length && !props.marks)) {
    // Inline points only; still ask for the tiles setting when we know the device.
    view.value = null;
    if (props.device) {
      try {
        view.value = await api().devicePlaces(props.device, { trace: false, from: new Date().toISOString() });
      } catch {
        /* default tiles */
      }
    }
    draw();
    return;
  }
  loading.value = true;
  try {
    view.value = await api().devicePlaces(props.device, { from: props.from, to: props.to, trace: !!props.from });
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e);
    view.value = null;
  } finally {
    loading.value = false;
  }
  draw();
}

function cssVar(name: string, fallback: string): string {
  return getComputedStyle(document.body).getPropertyValue(name).trim() || fallback;
}

function draw(): void {
  const m = map.value;
  if (!m) return;
  const t = view.value?.tiles ?? DEFAULT_TILES;
  if (!tiles || (tiles as unknown as { _url: string })._url !== t.url) {
    tiles?.remove();
    tiles = L.tileLayer(t.url, { attribution: t.attribution, maxZoom: 19 }).addTo(m);
  }
  layers?.remove();
  layers = L.layerGroup().addTo(m);
  const all: LatLon[] = [];
  const accent = cssVar("--q-primary", "#1976d2");
  const hot = cssVar("--q-negative", "#e53935");

  const v = view.value;
  if (v) {
    const max = Math.max(0, ...v.heat.map((c) => c.minutes));
    for (const c of v.heat) {
      L.circle([c.lat, c.lon], {
        radius: v.heat_cell_m / 2,
        stroke: false,
        fillColor: "#ff7043",
        fillOpacity: heatOpacity(c.minutes, max),
        interactive: true,
      })
        .bindTooltip(`${Math.round(c.minutes)} min`)
        .addTo(layers);
    }
    for (const seg of v.path) {
      const line = seg.map(([lat, lon]) => [lat, lon] as LatLon);
      all.push(...line);
      if (line.length > 1) L.polyline(line, { color: accent, weight: 3, opacity: 0.85 }).addTo(layers);
      else if (line.length) L.circleMarker(line[0], { radius: 3, color: accent }).addTo(layers);
    }
  }
  for (const p of pins(props.points, v)) {
    all.push([p.lat, p.lon]);
    L.circleMarker([p.lat, p.lon], {
      radius: 8,
      color: "#fff",
      weight: 2,
      fillColor: p.kind === "parking" ? hot : accent,
      fillOpacity: 1,
    })
      .bindTooltip(p.label, { permanent: true, direction: "top", offset: [0, -8], className: "pawn-map-label" })
      .bindPopup(`<b>${escapeHtml(p.label)}</b>${p.detail ? `<br>${escapeHtml(p.detail)}` : ""}<br><small>${p.lat.toFixed(5)}, ${p.lon.toFixed(5)}</small>`)
      .addTo(layers);
  }
  fitted = all;
  userMoved = false;
  fit();
}

function fit(): void {
  const m = map.value;
  const b = bounds(fitted);
  if (!m || !b) return;
  if (fitted.length === 1) m.setView(b[0], 17);
  else m.fitBounds(b, { padding: [24, 24], maxZoom: 17 });
}

function escapeHtml(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c] ?? c);
}

let resize: ResizeObserver | null = null;

onMounted(() => {
  if (!el.value) return;
  map.value = L.map(el.value, { zoomControl: true, scrollWheelZoom: false, attributionControl: true }).setView(
    [45.07, 7.68],
    12,
  );
  // Any press on the map (drag, zoom buttons, a pin) means the user is looking around.
  el.value.addEventListener("pointerdown", () => (userMoved = true), { passive: true });
  // Leaflet measures its box once; a block inside a resizing panel needs a nudge
  // (and a refit, until the user has moved the map).
  resize = new ResizeObserver(() => {
    map.value?.invalidateSize();
    if (!userMoved) fit();
  });
  resize.observe(el.value);
  void load();
});

onBeforeUnmount(() => {
  resize?.disconnect();
  map.value?.remove();
  map.value = null;
});

watch(
  () => [props.device, props.from, props.to, JSON.stringify(props.points)],
  () => void load(),
);

defineExpose({ reload: load });
</script>

<template>
  <div class="pawn-places-map">
    <div v-if="title" class="caption">{{ title }}</div>
    <div ref="el" class="map" :style="{ height }" />
    <div class="foot">
      <q-spinner v-if="loading" size="12px" />
      <span v-if="error" class="text-negative">Map data unavailable: {{ error }}</span>
      <span v-else-if="empty">Nothing recorded in this range.</span>
      <span v-else>{{ summary }}</span>
    </div>
  </div>
</template>

<style scoped>
.pawn-places-map {
  max-width: 640px;
}
.map {
  width: 100%;
  border: 1px solid var(--pawn-border);
  border-radius: 4px;
  z-index: 0;
}
.caption {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--pawn-muted);
  margin-bottom: 4px;
}
.foot {
  min-height: 16px;
  font-size: 12px;
  color: var(--pawn-muted);
  margin-top: 2px;
  display: flex;
  gap: 6px;
  align-items: center;
}
</style>

<style>
/* Dark theme: darken the raster tiles instead of needing a second tile server. */
body.body--dark .pawn-places-map .leaflet-tile-pane {
  filter: invert(1) hue-rotate(180deg) brightness(0.95) contrast(0.9);
}
body.body--dark .pawn-places-map .leaflet-container {
  background: #1d1d1d;
}
.pawn-map-label {
  font-size: 11px;
  padding: 1px 5px;
}
</style>
