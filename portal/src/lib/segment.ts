/** One option of components/SegmentedControl.vue. */
export interface SegmentOption<T extends string = string> {
  value: T;
  label: string;
  icon?: string;
  count?: number | null;
  tooltip?: string;
}

/** Index a key press moves the selection to, or null when the key isn't navigation. */
export function nextSegmentIndex(key: string, current: number, count: number): number | null {
  if (count <= 0) return null;
  const i = current < 0 ? 0 : current;
  switch (key) {
    case "ArrowRight":
    case "ArrowDown":
      return (i + 1) % count;
    case "ArrowLeft":
    case "ArrowUp":
      return (i - 1 + count) % count;
    case "Home":
      return 0;
    case "End":
      return count - 1;
    default:
      return null;
  }
}
