// Outlined Material Symbols as inline SVG strings (q-icon accepts them as
// `name`). Imported one by one so Vite tree-shakes the rest; the 4 MB symbols
// web font is never loaded. Use these for chrome (header, sidebars, settings)
// so icons share one stroke style.
import { isEncryptedKey } from "./noteText";
import {
  symOutlinedAccountTree,
  symOutlinedExtension,
  symOutlinedArticle,
  symOutlinedBrightnessAuto,
  symOutlinedCalendarToday,
  symOutlinedChatBubble,
  symOutlinedContentCut,
  symOutlinedCreateNewFolder,
  symOutlinedDarkMode,
  symOutlinedDashboard,
  symOutlinedDataObject,
  symOutlinedEventRepeat,
  symOutlinedPsychology,
  symOutlinedSearch,
  symOutlinedDescription,
  symOutlinedBolt,
  symOutlinedDevices,
  symOutlinedEditNote,
  symOutlinedFindInPage,
  symOutlinedFolder,
  symOutlinedFolderOpen,
  symOutlinedForum,
  symOutlinedPinDrop,
  symOutlinedGraphicEq,
  symOutlinedHandshake,
  symOutlinedHistory,
  symOutlinedImage,
  symOutlinedInbox,
  symOutlinedInventory2,
  symOutlinedKey,
  symOutlinedLeftPanelOpen,
  symOutlinedLightMode,
  symOutlinedList,
  symOutlinedMemory,
  symOutlinedMonitorHeart,
  symOutlinedLocalLibrary,
  symOutlinedMoreVert,
  symOutlinedNoteAdd,
  symOutlinedPalette,
  symOutlinedPictureAsPdf,
  symOutlinedRecordVoiceOver,
  symOutlinedRefresh,
  symOutlinedRightPanelOpen,
  symOutlinedSchedule,
  symOutlinedSell,
  symOutlinedSettings,
  symOutlinedSmartToy,
  symOutlinedSort,
  symOutlinedHub,
  symOutlinedToday,
  symOutlinedTravelExplore,
  symOutlinedTune,
  symOutlinedUploadFile,
} from "@quasar/extras/material-symbols-outlined";

export const ICONS = {
  leftPanel: symOutlinedLeftPanelOpen,
  rightPanel: symOutlinedRightPanelOpen,
  today: symOutlinedToday,
  calendar: symOutlinedCalendarToday,
  sessions: symOutlinedGraphicEq,
  inbox: symOutlinedInbox,
  more: symOutlinedMoreVert,
  key: symOutlinedKey,
  speakers: symOutlinedRecordVoiceOver,
  pulses: symOutlinedMonitorHeart,
  library: symOutlinedLocalLibrary,
  speech: symOutlinedGraphicEq,
  assistants: symOutlinedDevices,
  browser: symOutlinedTravelExplore,
  drops: symOutlinedBolt,
  brainmap: symOutlinedHub,
  settings: symOutlinedSettings,
  folder: symOutlinedFolder,
  folderOpen: symOutlinedFolderOpen,
  newFolder: symOutlinedCreateNewFolder,
  tree: symOutlinedAccountTree,
  recent: symOutlinedHistory,
  tag: symOutlinedSell,
  list: symOutlinedList,
  sort: symOutlinedSort,
  refresh: symOutlinedRefresh,
  chat: symOutlinedChatBubble,
  sideChat: symOutlinedForum,
  sideFile: symOutlinedFindInPage,
  clip: symOutlinedContentCut,
  archive: symOutlinedInventory2,
  noteAdd: symOutlinedNoteAdd,
  upload: symOutlinedUploadFile,
  scratch: symOutlinedEditNote,
  markdown: symOutlinedArticle,
  doc: symOutlinedDescription,
  pdf: symOutlinedPictureAsPdf,
  image: symOutlinedImage,
  modeAuto: symOutlinedBrightnessAuto,
  modeDark: symOutlinedDarkMode,
  modeLight: symOutlinedLightMode,
  palette: symOutlinedPalette,
  monitor: symOutlinedMonitorHeart,
  tune: symOutlinedTune,
  search: symOutlinedSearch,
} as const;

/** Settings nav icons, keyed by settings_registry group id. */
export const SETTINGS_GROUP_ICONS: Record<string, string> = {
  appearance: symOutlinedPalette,
  models: symOutlinedMemory,
  agent: symOutlinedSmartToy,
  skills: symOutlinedExtension,
  coworker: symOutlinedHandshake,
  emergence: symOutlinedPsychology,
  boards: symOutlinedAccountTree,
  capture: symOutlinedTravelExplore,
  library: symOutlinedLocalLibrary,
  vault: symOutlinedInventory2,
  scheduler: symOutlinedSchedule,
  matrix: symOutlinedForum,
  phone: symOutlinedPinDrop,
  portal: symOutlinedDashboard,
  status: symOutlinedMonitorHeart,
  activity: symOutlinedEventRepeat,
  config: symOutlinedDataObject,
  search: symOutlinedSearch,
};

export function settingsIcon(group: string): string {
  return SETTINGS_GROUP_ICONS[group] ?? symOutlinedTune;
}

/** File-type icon for a vault path. */
export function fileIcon(path: string): string {
  if (/\.(png|jpe?g|gif|webp|svg|bmp|avif)$/i.test(path)) return ICONS.image;
  if (/\.pdf$/i.test(path)) return ICONS.pdf;
  if (/\.(mp3|wav|m4a|ogg|flac|webm|opus)$/i.test(path)) return "audiotrack";
  if (isEncryptedKey(path)) return "lock";
  if (/\.md$/i.test(path)) return ICONS.markdown;
  return ICONS.doc;
}
