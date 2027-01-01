// Onion (Tor) addresses. Your own browser cannot open them, and asking a DNS
// server for one would tell it which site you want: they go to the Tor view
// of the Browser tab, never to a plain link.

/** Host of a URL or of a bare `host[:port][/path]`, lower case; "" if none. */
export function hostName(url: string): string {
  const v = url.trim();
  if (!v || /\s/.test(v)) return "";
  try {
    return new URL(/^[a-z][a-z0-9+.-]*:\/\//i.test(v) ? v : `http://${v}`).hostname.replace(/\.$/, "").toLowerCase();
  } catch {
    return "";
  }
}

export function isOnion(url: string): boolean {
  return hostName(url).endsWith(".onion");
}

/** A 56-character host is unreadable: `2gzyxa5i…clen53wid.onion`. */
export function shortOnion(host: string): string {
  const m = /^(.*?)([a-z2-7]{56})\.onion$/.exec(host);
  return m ? `${m[1]}${m[2].slice(0, 8)}…${m[2].slice(-6)}.onion` : host;
}
