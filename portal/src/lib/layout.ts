/** QPage style-fn: fill the viewport below the header so panels scroll inside. */
export function pageStyle(offset: number): Record<string, string> {
  return { height: `calc(100vh - ${offset}px)`, minHeight: "0" };
}
