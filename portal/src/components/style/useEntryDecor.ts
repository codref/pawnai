// What a sidebar row draws from its entry style: icon (custom or default),
// icon tint, and the header stripe. Shared by chat, board, folder and file rows.
import { computed, type MaybeRefOrGetter, toValue } from "vue";
import type { StyleKind } from "@/api";
import { headerAccent, headerBackground, swatchVar } from "@/lib/palette";
import { useStylesStore } from "@/stores/styles";

export function useEntryDecor(
  kind: StyleKind,
  ref_: MaybeRefOrGetter<string>,
  defaultIcon: MaybeRefOrGetter<string>,
) {
  const styles = useStylesStore();
  const style = computed(() => styles.entry(kind, toValue(ref_)));
  const icon = computed(() => style.value?.icon || toValue(defaultIcon));
  /** Explicit tint, else the header's lead colour (folders read as coloured). */
  const tint = computed(
    () => swatchVar(style.value?.icon_tint) ?? (kind === "folder" ? headerAccent(style.value?.header) : null),
  );
  const iconStyle = computed(() => (tint.value ? { color: tint.value } : undefined));
  const stripe = computed(() => headerBackground(style.value?.header, "180deg"));
  const stripeClass = computed(() => (stripe.value ? "pawn-stripe" : ""));
  const stripeStyle = computed(() =>
    stripe.value
      ? { "--pawn-stripe": stripe.value, "--pawn-stripe-accent": headerAccent(style.value?.header) ?? "transparent" }
      : undefined,
  );
  return { style, icon, iconStyle, stripeClass, stripeStyle };
}
