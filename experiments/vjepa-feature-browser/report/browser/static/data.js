// The browser's one data interface (schema vfb/1). Every view reads through a DataSource and nothing else, so:
//  - the public page serves the static bundle written by pack.py (base "data/");
//  - the local live mode (`steerlab inspect --video`, later) serves the same paths from a server, plus datasets the
//    public build never lists (the evaluation-only robot frames);
//  - a new dictionary (note 2's per-patch SAE, v2) is one more entry in manifest.dictionaries and one more folder.
// Set <html data-source="..."> to point the page at another base URL.

export class DataSource {
  constructor(base) {
    this.base = base.endsWith("/") ? base : base + "/";
    this.cache = new Map();
  }
  url(path) { return this.base + path; }
  json(path) {
    if (!this.cache.has(path)) {
      const p = fetch(this.url(path)).then((r) => {
        if (!r.ok) throw new Error(`${r.status} ${r.statusText}: ${path}`);
        return r.json();
      });
      p.catch(() => this.cache.delete(path));
      this.cache.set(path, p);
    }
    return this.cache.get(path);
  }
  manifest() { return this.json("manifest.json"); }
  features(dict) { return this.json(`${dict}/features.json`); }
  feature(dict, ds, id) { return this.json(`${dict}/${ds}/f/${id}.json`); }
  featureUrl(dict, ds, id) { return this.url(`${dict}/${ds}/f/${id}.json`); }
  clips(ds) { return this.json(`${ds}/clips.json`); }
  clip(dict, ds, clip, block) { return this.json(`${dict}/${ds}/c/${clip}.b${block}.json`); }
  surprise(ds, clip) { return this.json(`${ds}/s/${clip}.json`); }
  steer(ds) { return this.json(`${ds}/steer.json`).catch(() => null); }
  decoded(ds) { return this.json(`${ds}/decoded.json`).catch(() => null); }
  fileUrl(ds, rel) { return this.url(`${ds}/${rel}`); }
  spriteUrl(ds, clip) { return this.url(`${ds}/sprites/${clip}.jpg`); }
}

export function bytes(b64) {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

// Heatmap string -> Uint8Array(2048): token = t*256 + row*16 + col. Sparse triples, or "Q" + dense at 4 bits.
export function heat(str) {
  const out = new Uint8Array(2048);
  if (!str) return out;
  if (str[0] === "Q") {
    const b = bytes(str.slice(1));
    for (let i = 0; i < b.length; i++) { out[2 * i] = (b[i] >> 4) * 17; out[2 * i + 1] = (b[i] & 15) * 17; }
    return out;
  }
  const b = bytes(str);
  for (let i = 0; i + 2 < b.length; i += 3) out[(b[i] << 8) | b[i + 1]] = b[i + 2];
  return out;
}

const images = new Map();
export function sprite(url) {
  if (!images.has(url)) {
    images.set(url, new Promise((res, rej) => {
      const im = new Image();
      im.decoding = "async";
      im.onload = () => res(im);
      im.onerror = () => { images.delete(url); rej(new Error("sprite " + url)); };
      im.src = url;
    }));
  }
  return images.get(url);
}
