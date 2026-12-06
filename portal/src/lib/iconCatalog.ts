// Curated Material Icons (font names, loaded in main.ts) offered by the
// appearance picker. Any valid name also works if typed in the search box.

export interface IconGroup {
  label: string;
  icons: string[];
}

export const ICON_GROUPS: IconGroup[] = [
  {
    label: "Work",
    icons: [
      "work", "business_center", "assignment", "task_alt", "checklist", "event", "calendar_month",
      "schedule", "timer", "flag", "outlined_flag", "push_pin", "inventory_2", "folder_special",
      "description", "article", "receipt_long", "request_quote", "payments", "trending_up",
      "insights", "analytics", "query_stats", "gavel",
    ],
  },
  {
    label: "People",
    icons: [
      "person", "group", "groups", "diversity_3", "handshake", "support_agent", "face",
      "record_voice_over", "forum", "chat", "mail", "call", "contact_page", "badge",
    ],
  },
  {
    label: "Ideas",
    icons: [
      "lightbulb", "psychology", "auto_awesome", "emoji_objects", "science", "biotech", "explore",
      "travel_explore", "school", "menu_book", "auto_stories", "bookmark", "star", "favorite",
      "bolt", "rocket_launch", "local_fire_department", "diamond", "extension", "hub",
    ],
  },
  {
    label: "Tech",
    icons: [
      "terminal", "code", "data_object", "memory", "dns", "storage", "cloud", "router", "lan",
      "security", "lock", "key", "bug_report", "build", "construction", "smart_toy",
      "developer_board", "api", "webhook", "sync",
    ],
  },
  {
    label: "Media",
    icons: [
      "mic", "headphones", "graphic_eq", "music_note", "movie", "photo_camera", "image", "palette",
      "brush", "draw", "edit_note", "podcasts", "radio", "videocam",
    ],
  },
  {
    label: "Places",
    icons: [
      "home", "apartment", "location_city", "public", "map", "place", "flight", "train",
      "directions_car", "restaurant", "local_cafe", "park", "fitness_center", "beach_access",
    ],
  },
  {
    label: "Signals",
    icons: [
      "warning", "error", "report", "priority_high", "help", "info", "visibility", "radar",
      "track_changes", "notifications", "campaign", "shield", "token", "all_inclusive", "blur_on",
      "hexagon", "change_history", "circle", "square", "pentagon",
    ],
  },
];

export const ALL_ICONS: string[] = ICON_GROUPS.flatMap((g) => g.icons);

/** Icons whose name matches every word of the query (`_` counts as a space). */
export function searchIcons(query: string): string[] {
  const words = query.toLowerCase().trim().split(/\s+/).filter(Boolean);
  if (!words.length) return ALL_ICONS;
  return ALL_ICONS.filter((name) => {
    const hay = name.replace(/_/g, " ");
    return words.every((w) => hay.includes(w));
  });
}

/** A typed name that could be a Material icon (same rule as the server). */
export function isIconName(name: string): boolean {
  return /^[a-z0-9_]{1,48}$/.test(name);
}
