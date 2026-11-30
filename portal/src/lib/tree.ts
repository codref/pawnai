/** A node for components/TreeList.vue. */
export interface TreeItem {
  key: string;
  children?: TreeItem[];
  /** Children not loaded yet: expanding emits `lazy-load`. */
  lazy?: boolean;
  /** Force a chevron even with no (loaded) children. */
  expandable?: boolean;
}
