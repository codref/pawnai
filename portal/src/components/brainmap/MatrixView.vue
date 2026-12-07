<script setup lang="ts">
// Matrix view: the analysis-of-competing-hypotheses grid. Facts are rows,
// claims are columns (least contradicted first), each cell says whether the
// fact fits the claim or goes against it. Sorted by diagnosticity, a row that
// splits the claims sits on top: it is the fastest way to see why one leads.
import { computed, ref } from "vue";
import type { CaseLayout, MatrixRow, Rating } from "@/lib/brainmap/case";
import { kindMeta } from "@/lib/brainmap/boards";

const props = defineProps<{ layout: CaseLayout; selected: string | null }>();
const emit = defineEmits<{ open: [id: string, ev: MouseEvent] }>();

type Sort = "diag" | "weight" | "title";
const sort = ref<Sort>("diag");

const rows = computed<MatrixRow[]>(() => {
  const list = [...props.layout.matrix];
  if (sort.value === "weight") list.sort((a, b) => b.weight - a.weight || b.diag - a.diag);
  else if (sort.value === "title") list.sort((a, b) => a.fact.title.localeCompare(b.fact.title));
  return list;
});

const MARK: Record<Rating, string> = { for: "✓", against: "✗", resolves: "★", context: "·" };
const TITLE: Record<Rating, string> = {
  for: "fits this claim",
  against: "goes against this claim",
  resolves: "settles this claim",
  context: "mentions it",
};

function diagLabel(d: number): string {
  return d >= 1.5 ? "splits" : d <= 0.5 ? "fits all" : "some";
}
</script>

<template>
  <div class="matrix-wrap">
    <div v-if="!layout.claims.length" class="empty">
      The matrix needs claims: add candidate answers to the question in the Case view.
    </div>
    <div v-else-if="!rows.length" class="empty">No evidence is tied to a claim yet.</div>
    <table v-else class="matrix">
      <thead>
        <tr>
          <th class="fact-h">
            Evidence
            <span class="sorts">
              sort:
              <a :class="{ on: sort === 'diag' }" href="#" @click.prevent="sort = 'diag'">tells apart</a>
              <a :class="{ on: sort === 'weight' }" href="#" @click.prevent="sort = 'weight'">sources</a>
              <a :class="{ on: sort === 'title' }" href="#" @click.prevent="sort = 'title'">A–Z</a>
            </span>
          </th>
          <th
            v-for="c in layout.claims"
            :key="c.claim.id"
            class="claim-h"
            :class="{ leading: layout.leading === c.claim.id, proposed: c.claim.proposed }"
          >
            <div class="ctitle" :title="c.claim.title">{{ c.claim.title }}</div>
            <div class="score">
              <span class="f">✓ {{ c.forWeight }}</span>
              <span class="a">✗ {{ c.againstWeight }}</span>
            </div>
          </th>
          <th class="diag-h">Tells apart</th>
        </tr>
      </thead>
      <tbody>
        <tr
          v-for="r in rows"
          :key="r.fact.id"
          :class="{ selected: selected === r.fact.id }"
          @click="(e) => emit('open', r.fact.id, e)"
        >
          <td class="fact">
            <i class="dot" :style="{ background: kindMeta(r.fact.kind).pin }" />
            <span class="ftitle">{{ r.fact.title }}</span>
            <span v-if="r.weight > 1" class="w">×{{ r.weight }}</span>
          </td>
          <td
            v-for="c in layout.claims"
            :key="c.claim.id"
            class="cell"
            :class="r.cells[c.claim.id] ? `r-${r.cells[c.claim.id]}` : ''"
            :title="r.cells[c.claim.id] ? TITLE[r.cells[c.claim.id]!] : 'no bearing'"
          >
            {{ r.cells[c.claim.id] ? MARK[r.cells[c.claim.id]!] : "" }}
          </td>
          <td class="diag" :class="`d-${diagLabel(r.diag).replace(' ', '-')}`">{{ diagLabel(r.diag) }}</td>
        </tr>
      </tbody>
    </table>
    <div class="legend">
      ✓ fits · ✗ against · ★ settles. Claims are ranked by the evidence against them: the one with the least
      against leads, not the one with the most for.
    </div>
  </div>
</template>

<style scoped>
.matrix-wrap {
  padding: 4px 16px 80px;
  color: #dfe6ee;
}
.empty {
  padding: 40px 0;
  text-align: center;
  color: rgba(223, 230, 238, 0.6);
}
.matrix {
  border-collapse: collapse;
  font-size: 12.5px;
  min-width: 100%;
}
th,
td {
  border-bottom: 1px solid rgba(220, 230, 240, 0.08);
  padding: 5px 8px;
}
thead th {
  position: sticky;
  top: 0;
  background: #0a0d12;
  z-index: 1;
  text-align: center;
  vertical-align: bottom;
  font-weight: 500;
}
.fact-h {
  text-align: left !important;
  min-width: 320px;
}
.sorts {
  margin-left: 10px;
  font-size: 11px;
  opacity: 0.7;
}
.sorts a {
  color: inherit;
  margin-left: 6px;
}
.sorts a.on {
  color: #5ce1ff;
  text-decoration: none;
}
.claim-h {
  max-width: 160px;
  min-width: 110px;
}
.claim-h.leading {
  box-shadow: inset 0 -2px 0 #ffd23f;
}
.claim-h.proposed .ctitle {
  font-style: italic;
  opacity: 0.8;
}
.ctitle {
  display: -webkit-box;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
  overflow: hidden;
}
.score {
  font-family: var(--pawn-mono, monospace);
  font-size: 11px;
  display: flex;
  gap: 8px;
  justify-content: center;
  margin-top: 2px;
}
.score .f {
  color: #3dffb0;
}
.score .a {
  color: #ff6b84;
}
tbody tr {
  cursor: pointer;
}
tbody tr:hover {
  background: rgba(92, 225, 255, 0.06);
}
tbody tr.selected {
  background: rgba(255, 210, 63, 0.1);
}
.fact {
  display: flex;
  gap: 6px;
  align-items: baseline;
}
.dot {
  flex: none;
  width: 7px;
  height: 7px;
  border-radius: 50%;
}
.ftitle {
  flex: 1;
}
.w {
  font-family: var(--pawn-mono, monospace);
  color: #5ce1ff;
  font-size: 11px;
}
.cell {
  text-align: center;
  font-size: 14px;
}
.r-for {
  color: #3dffb0;
  background: rgba(61, 255, 176, 0.07);
}
.r-against {
  color: #ff6b84;
  background: rgba(255, 59, 92, 0.09);
}
.r-resolves {
  color: #ffd23f;
}
.r-context {
  color: rgba(223, 230, 238, 0.5);
}
.diag {
  text-align: center;
  font-size: 11px;
  color: rgba(223, 230, 238, 0.55);
}
.d-splits {
  color: #ffd23f;
}
.legend {
  margin-top: 10px;
  font-size: 11.5px;
  color: rgba(223, 230, 238, 0.5);
}
</style>
