/** Procedural PBR texture sets for the room: nothing here is a downloaded asset. */
import * as THREE from "three";

export type SurfaceMaps = { map: THREE.Texture; normalMap: THREE.Texture; roughnessMap: THREE.Texture };

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function canvas(w: number, h: number) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return [c, c.getContext("2d", { willReadFrequently: true })!] as const;
}

function finish(c: HTMLCanvasElement, opts: { repeat?: [number, number]; srgb?: boolean } = {}) {
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = opts.srgb === false ? THREE.NoColorSpace : THREE.SRGBColorSpace;
  tex.anisotropy = 16;
  if (opts.repeat) {
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(...opts.repeat);
  }
  return tex;
}

/** Turns a greyscale height canvas into a tangent-space normal map (wrapping at the edges). */
function normalFromHeight(height: HTMLCanvasElement, strength: number) {
  const { width: w, height: h } = height;
  const src = height.getContext("2d")!.getImageData(0, 0, w, h).data;
  const [out, g] = canvas(w, h);
  const img = g.createImageData(w, h);
  const at = (x: number, y: number) => src[(((y + h) % h) * w + ((x + w) % w)) * 4];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const dx = ((at(x - 1, y) - at(x + 1, y)) / 255) * strength;
      const dy = ((at(x, y - 1) - at(x, y + 1)) / 255) * strength;
      const inv = 1 / Math.hypot(dx, dy, 1);
      const i = (y * w + x) * 4;
      img.data[i] = (dx * inv * 0.5 + 0.5) * 255;
      img.data[i + 1] = (-dy * inv * 0.5 + 0.5) * 255;
      img.data[i + 2] = (inv * 0.5 + 0.5) * 255;
      img.data[i + 3] = 255;
    }
  }
  g.putImageData(img, 0, 0);
  return out;
}

/** Roughness lives in the green channel: maps a height canvas into [lo, hi], valleys rougher. */
function roughnessFromHeight(height: HTMLCanvasElement, lo: number, hi: number) {
  const { width: w, height: h } = height;
  const src = height.getContext("2d")!.getImageData(0, 0, w, h);
  const d = src.data;
  for (let i = 0; i < d.length; i += 4) {
    const v = (hi - (d[i] / 255) * (hi - lo)) * 255;
    d[i] = d[i + 1] = d[i + 2] = v;
  }
  const [out, g] = canvas(w, h);
  g.putImageData(src, 0, 0);
  return out;
}

function surface(
  albedo: HTMLCanvasElement,
  height: HTMLCanvasElement,
  opts: { repeat?: [number, number]; bump: number; rough: [number, number] },
): SurfaceMaps {
  return {
    map: finish(albedo, { repeat: opts.repeat }),
    normalMap: finish(normalFromHeight(height, opts.bump), { repeat: opts.repeat, srgb: false }),
    roughnessMap: finish(roughnessFromHeight(height, ...opts.rough), { repeat: opts.repeat, srgb: false }),
  };
}

export type WoodTone = { hue: number; light: number; planks: number; repeat?: [number, number]; size?: [number, number] };

/** Boards with wavy grain and the odd knot; the default tone is oiled walnut. */
export function woodSurface(tone: WoodTone = { hue: 22, light: 23, planks: 5 }): SurfaceMaps {
  const [W, H] = tone.size ?? [4096, 2048];
  const [a, ga] = canvas(W, H);
  const [hgt, gh] = canvas(W / 2, H / 2);
  const r = mulberry32(7);
  gh.fillStyle = "#b0b0b0";
  gh.fillRect(0, 0, W / 2, H / 2);
  const planks = tone.planks;
  const ph = H / planks;
  for (let p = 0; p < planks; p++) {
    const y0 = p * ph;
    const hue = tone.hue + r() * 8;
    const light = tone.light + r() * 9;
    ga.fillStyle = `hsl(${hue} ${38 + r() * 10}% ${light}%)`;
    ga.fillRect(0, y0, W, ph);
    ga.save();
    ga.beginPath();
    ga.rect(0, y0, W, ph);
    ga.clip();
    gh.save();
    gh.beginPath();
    gh.rect(0, y0 / 2, W / 2, ph / 2);
    gh.clip();
    const knots = Array.from({ length: r() < 0.6 ? 1 : 0 }, () => ({ x: r() * W, y: y0 + ph * (0.3 + r() * 0.4), s: 40 + r() * 50 }));
    const bend = (x: number, y: number) => {
      let off = Math.sin(x * 0.0016 + p * 1.7) * 14 + Math.sin(x * 0.0051 + p) * 5;
      for (const k of knots) {
        const dx = x - k.x;
        const dy = y - k.y;
        off += (Math.sign(dy) || 1) * k.s * 1.6 * Math.exp(-(dx * dx) / (k.s * k.s * 14) - Math.abs(dy) / (k.s * 2.2));
      }
      return off;
    };
    for (let i = 0; i < 520; i++) {
      const y = y0 + r() * ph;
      const dark = r() < 0.62;
      const alpha = dark ? 0.05 + r() * 0.2 : 0.03 + r() * 0.09;
      const width = 0.5 + r() * r() * 5;
      ga.strokeStyle = dark ? `rgba(28,13,6,${alpha})` : `rgba(214,150,96,${alpha})`;
      ga.lineWidth = width;
      gh.strokeStyle = dark ? `rgba(40,40,40,${alpha * 1.6})` : `rgba(235,235,235,${alpha})`;
      gh.lineWidth = Math.max(0.5, width / 2);
      ga.beginPath();
      gh.beginPath();
      for (let x = -32; x <= W + 32; x += 32) {
        const yy = y + bend(x, y);
        if (x === -32) {
          ga.moveTo(x, yy);
          gh.moveTo(x / 2, yy / 2);
        } else {
          ga.lineTo(x, yy);
          gh.lineTo(x / 2, yy / 2);
        }
      }
      ga.stroke();
      gh.stroke();
    }
    for (const k of knots) {
      const grad = ga.createRadialGradient(k.x, k.y, 0, k.x, k.y, k.s);
      grad.addColorStop(0, "rgba(18,8,4,0.9)");
      grad.addColorStop(0.5, "rgba(40,18,8,0.55)");
      grad.addColorStop(1, "rgba(40,18,8,0)");
      ga.fillStyle = grad;
      ga.beginPath();
      ga.ellipse(k.x, k.y, k.s * 1.5, k.s * 0.75, 0, 0, Math.PI * 2);
      ga.fill();
    }
    // pores: short dark dashes along the grain
    for (let i = 0; i < 5200; i++) {
      const x = r() * W;
      const y = y0 + r() * ph;
      const len = 6 + r() * 26;
      ga.fillStyle = `rgba(16,8,4,${0.1 + r() * 0.22})`;
      ga.fillRect(x, y + bend(x, y), len, 1);
      gh.fillStyle = `rgba(20,20,20,${0.25 + r() * 0.3})`;
      gh.fillRect(x / 2, (y + bend(x, y)) / 2, len / 2, 1);
    }
    ga.restore();
    gh.restore();
    // the joint between boards
    ga.fillStyle = "rgba(8,4,2,0.8)";
    ga.fillRect(0, y0 - 1.5, W, 3);
    gh.fillStyle = "#101010";
    gh.fillRect(0, y0 / 2 - 1, W / 2, 2);
  }
  return surface(a, hgt, { bump: 2.2, rough: [0.28, 0.62], repeat: tone.repeat });
}

/** Painted plaster with a faint trowel texture. */
export function plasterSurface(): SurfaceMaps {
  const S = 1024;
  const [a, ga] = canvas(S, S);
  const [hgt, gh] = canvas(S, S);
  const r = mulberry32(21);
  ga.fillStyle = "#a59b8c";
  ga.fillRect(0, 0, S, S);
  gh.fillStyle = "#808080";
  gh.fillRect(0, 0, S, S);
  for (let i = 0; i < 260; i++) {
    const x = r() * S;
    const y = r() * S;
    const rad = 40 + r() * 160;
    const up = r() < 0.5;
    for (const [g, tone] of [
      [ga, up ? "255,248,236" : "60,50,42"],
      [gh, up ? "255,255,255" : "0,0,0"],
    ] as const) {
      // drawn at the wrapped positions too, so the tile repeats without a seam
      for (const ox of [-S, 0, S]) {
        for (const oy of [-S, 0, S]) {
          const grad = g.createRadialGradient(x + ox, y + oy, 0, x + ox, y + oy, rad);
          grad.addColorStop(0, `rgba(${tone},${g === ga ? 0.035 : 0.06})`);
          grad.addColorStop(1, `rgba(${tone},0)`);
          g.fillStyle = grad;
          g.fillRect(x + ox - rad, y + oy - rad, rad * 2, rad * 2);
        }
      }
    }
  }
  for (let i = 0; i < 60000; i++) {
    const x = r() * S;
    const y = r() * S;
    const up = r() < 0.5;
    gh.fillStyle = up ? `rgba(255,255,255,${r() * 0.2})` : `rgba(0,0,0,${r() * 0.2})`;
    gh.fillRect(x, y, 1 + r() * 2, 1 + r() * 2);
    ga.fillStyle = up ? `rgba(255,250,240,${r() * 0.03})` : `rgba(30,24,20,${r() * 0.04})`;
    ga.fillRect(x, y, 2, 2);
  }
  return surface(a, hgt, { repeat: [3, 2], bump: 1.4, rough: [0.8, 0.98] });
}

/** Plain-weave linen: warp and weft threads of uneven thickness. */
export function linenSurface(): SurfaceMaps {
  const S = 512;
  const [a, ga] = canvas(S, S);
  const [hgt, gh] = canvas(S, S);
  const r = mulberry32(99);
  ga.fillStyle = "#b3a78f";
  ga.fillRect(0, 0, S, S);
  gh.fillStyle = "#606060";
  gh.fillRect(0, 0, S, S);
  const pitch = 8;
  for (let i = 0; i < S / pitch; i++) {
    const t = 3 + r() * 3.2;
    const shade = 0.06 + r() * 0.12;
    for (let j = 0; j < S / pitch; j++) {
      const over = (i + j) % 2 === 0;
      // weft (horizontal) thread segment, raised where it passes over the warp
      gh.fillStyle = over ? "#e8e8e8" : "#8a8a8a";
      gh.fillRect(j * pitch, i * pitch + (pitch - t) / 2, pitch, t);
      gh.fillStyle = over ? "#8a8a8a" : "#e8e8e8";
      gh.fillRect(j * pitch + (pitch - t) / 2, i * pitch, t, pitch);
      ga.fillStyle = over ? `rgba(255,246,225,${shade})` : `rgba(60,48,34,${shade})`;
      ga.fillRect(j * pitch, i * pitch, pitch, pitch);
    }
  }
  return surface(a, hgt, { repeat: [14, 30], bump: 1.6, rough: [0.82, 1] });
}

/** Fine speckle for anodised aluminium and matte plastics. */
export function grainNormal(repeat: [number, number], strength = 0.5) {
  const S = 256;
  const [hgt, g] = canvas(S, S);
  const r = mulberry32(5);
  const img = g.createImageData(S, S);
  for (let i = 0; i < img.data.length; i += 4) {
    const v = 110 + r() * 40;
    img.data[i] = img.data[i + 1] = img.data[i + 2] = v;
    img.data[i + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  return finish(normalFromHeight(hgt, strength), { repeat, srgb: false });
}

/**
 * The view across the street on a snowy night: towers in four depths with setbacks, lit rooms, snow on every ledge,
 * haze thickening with distance, a sky lit from below and the glow of the street. Square, horizon at 74% of its height.
 */
export function cityTexture() {
  const S = 4096;
  const [c, g] = canvas(S, S);
  const r = mulberry32(1337);
  const horizon = S * 0.74;
  const sky = g.createLinearGradient(0, 0, 0, horizon);
  sky.addColorStop(0, "#1b1d2c");
  sky.addColorStop(0.5, "#34303f");
  sky.addColorStop(0.85, "#6b5350");
  sky.addColorStop(1, "#8a6450");
  g.fillStyle = sky;
  g.fillRect(0, 0, S, S);
  // low cloud, lit from the streets
  for (let i = 0; i < 110; i++) {
    const x = r() * S;
    const y = horizon * (0.05 + r() * 0.85);
    const rad = 220 + r() * 640;
    const grad = g.createRadialGradient(x, y, 0, x, y, rad);
    const warmth = r();
    grad.addColorStop(0, `rgba(${150 + warmth * 60},${130 + warmth * 20},${150 - warmth * 30},${0.03 + r() * 0.06})`);
    grad.addColorStop(1, "rgba(150,135,150,0)");
    g.fillStyle = grad;
    g.fillRect(x - rad, y - rad * 0.45, rad * 2, rad * 0.9);
  }

  const warm = ["#ffd9a0", "#ffc478", "#ffe9c4", "#ffb35c", "#fff2dc", "#ffcf8a"];
  const cool = ["#bcd7ff", "#9fe6ff", "#e4f0ff", "#cfe0ff"];
  const snow = (x: number, y: number, w: number, depth: number, alpha: number) => {
    g.fillStyle = `rgba(226,234,250,${alpha})`;
    g.beginPath();
    g.moveTo(x - 2, y + 1);
    for (let px = 0; px <= w + 4; px += 6) g.lineTo(x - 2 + px, y - depth * (0.55 + 0.45 * Math.sin(px * 0.07 + x)));
    g.lineTo(x + w + 2, y + 1);
    g.fill();
  };
  const layers = [
    { tone: [58, 52, 66], min: 500, max: 1500, width: [70, 190], lit: 0.1, alpha: 0.4, cell: 9, fog: 0.34 },
    { tone: [38, 37, 52], min: 700, max: 2000, width: [110, 260], lit: 0.14, alpha: 0.6, cell: 14, fog: 0.24 },
    { tone: [22, 24, 36], min: 900, max: 2500, width: [170, 380], lit: 0.17, alpha: 0.85, cell: 24, fog: 0.14 },
    { tone: [11, 13, 20], min: 1200, max: 2900, width: [300, 620], lit: 0.2, alpha: 1, cell: 46, fog: 0 },
  ];
  for (const layer of layers) {
    let x = -200 - r() * 200;
    while (x < S) {
      const w = layer.width[0] + r() * (layer.width[1] - layer.width[0]);
      const h = layer.min + r() * r() * (layer.max - layer.min);
      const [tr, tg, tb] = layer.tone;
      // a tower is up to three stacked blocks, each set back from the one below
      const blocks: { x: number; top: number; w: number; h: number }[] = [];
      let bx = x;
      let bw = w;
      let base = horizon + 700;
      let remaining = h + 700;
      const tiers = 1 + Math.floor(r() * 3);
      for (let t = 0; t < tiers; t++) {
        const bh = t === tiers - 1 ? remaining : remaining * (0.45 + r() * 0.25);
        blocks.push({ x: bx, top: base - bh, w: bw, h: bh });
        base -= bh;
        remaining -= bh;
        const inset = bw * (0.08 + r() * 0.12);
        bx += inset;
        bw -= inset * 2;
      }
      const palette = r() < 0.72 ? warm : cool;
      const office = r() < 0.3;
      for (const blk of blocks) {
        const face = g.createLinearGradient(blk.x, 0, blk.x + blk.w, 0);
        face.addColorStop(0, `rgb(${tr + 10},${tg + 10},${tb + 12})`);
        face.addColorStop(0.62, `rgb(${tr + 3},${tg + 3},${tb + 4})`);
        face.addColorStop(0.63, `rgb(${tr - 5},${tg - 5},${tb - 4})`);
        face.addColorStop(1, `rgb(${tr - 8},${tg - 8},${tb - 6})`);
        g.fillStyle = face;
        g.fillRect(blk.x, blk.top, blk.w, blk.h);
        const cell = layer.cell;
        const cols = Math.max(2, Math.floor((blk.w - cell) / cell));
        const rows = Math.floor((blk.h - cell) / (cell * 1.35));
        const pad = (blk.w - cols * cell) / 2;
        for (let j = 0; j < rows; j++) {
          const y = blk.top + cell * 0.8 + j * cell * 1.35;
          if (y > horizon + 500) break;
          const floorLit = office && r() < 0.2;
          for (let i = 0; i < cols; i++) {
            const wx = blk.x + pad + i * cell + cell * 0.2;
            const ww = cell * 0.6;
            const wh = cell * 0.85;
            if (!floorLit && r() > layer.lit) {
              // an unlit pane still catches the sky
              g.fillStyle = `rgba(110,120,150,${0.05 * layer.alpha})`;
              g.fillRect(wx, y, ww, wh);
              continue;
            }
            g.globalAlpha = layer.alpha * (0.35 + r() * 0.65);
            g.fillStyle = palette[Math.floor(r() * palette.length)];
            g.fillRect(wx, y, ww, wh);
            if (cell > 20) {
              // near rooms: a blind half down, a mullion, something inside
              g.globalAlpha = layer.alpha * 0.5;
              g.fillStyle = `rgb(${tr},${tg},${tb})`;
              g.fillRect(wx + ww / 2 - 1, y, 2, wh);
              if (r() < 0.5) g.fillRect(wx, y, ww, wh * (0.15 + r() * 0.4));
              if (r() < 0.3) g.fillRect(wx + ww * r() * 0.6, y + wh * 0.55, ww * 0.3, wh * 0.45);
            }
          }
        }
        g.globalAlpha = 1;
        snow(blk.x, blk.top, blk.w, 3 + layer.cell * 0.22, 0.4 + layer.alpha * 0.5);
        if (layer.cell > 20) {
          // sills carry a line of snow on the near towers
          g.fillStyle = `rgba(226,234,250,${0.22 * layer.alpha})`;
          for (let j = 0; j < rows; j += 1) g.fillRect(blk.x, blk.top + layer.cell * 0.8 + j * layer.cell * 1.35 + layer.cell * 0.88, blk.w, 2);
        }
      }
      const crown = blocks[blocks.length - 1];
      const pick = r();
      if (pick < 0.22) {
        // a water tank on legs
        const tw = Math.min(crown.w * 0.4, layer.cell * 3.2);
        const tx = crown.x + crown.w * (0.15 + r() * 0.4);
        g.fillStyle = `rgb(${tr - 4},${tg - 4},${tb - 2})`;
        g.fillRect(tx, crown.top - tw * 1.3, tw, tw);
        g.fillRect(tx + tw * 0.1, crown.top - tw * 0.3, tw * 0.08, tw * 0.3);
        g.fillRect(tx + tw * 0.82, crown.top - tw * 0.3, tw * 0.08, tw * 0.3);
        snow(tx, crown.top - tw * 1.3, tw, 4 + layer.cell * 0.2, 0.5 + layer.alpha * 0.4);
      } else if (pick < 0.36) {
        g.fillStyle = `rgb(${tr},${tg},${tb})`;
        g.fillRect(crown.x + crown.w / 2 - 2, crown.top - layer.cell * 6, 4, layer.cell * 6);
        g.fillStyle = "#ff4a3a";
        g.beginPath();
        g.arc(crown.x + crown.w / 2, crown.top - layer.cell * 6, 3 + layer.cell * 0.12, 0, Math.PI * 2);
        g.fill();
      }
      x += w + r() * layer.width[0] * 0.5;
    }
    if (layer.fog > 0) {
      // snow in the air between this row of towers and the next
      const fog = g.createLinearGradient(0, 0, 0, S);
      fog.addColorStop(0, `rgba(120,112,128,${layer.fog * 0.6})`);
      fog.addColorStop(0.7, `rgba(150,128,122,${layer.fog})`);
      fog.addColorStop(1, `rgba(170,140,120,${layer.fog})`);
      g.fillStyle = fog;
      g.fillRect(0, 0, S, S);
    }
  }
  // street level: lamps, signs, headlights, all bleeding into the snow
  for (let i = 0; i < 520; i++) {
    const x = r() * S;
    const y = horizon + 40 + r() * 620;
    const rad = 14 + r() * 80;
    const hue = r() < 0.66 ? "255,176,92" : r() < 0.5 ? "120,220,255" : r() < 0.5 ? "255,92,120" : "255,240,210";
    const glow = g.createRadialGradient(x, y, 0, x, y, rad);
    glow.addColorStop(0, `rgba(${hue},${0.55 + r() * 0.4})`);
    glow.addColorStop(0.25, `rgba(${hue},0.3)`);
    glow.addColorStop(1, `rgba(${hue},0)`);
    g.fillStyle = glow;
    g.fillRect(x - rad, y - rad, rad * 2, rad * 2);
  }
  // halation: every light blooms a little in the wet air
  const [soft, gs] = canvas(S / 4, S / 4);
  gs.filter = "blur(6px) brightness(1.3)";
  gs.drawImage(c, 0, 0, S / 4, S / 4);
  g.globalCompositeOperation = "lighter";
  g.globalAlpha = 0.28;
  g.drawImage(soft, 0, 0, S, S);
  g.globalCompositeOperation = "source-over";
  g.globalAlpha = 1;
  const tex = finish(c);
  tex.generateMipmaps = true;
  return tex;
}

export function spineTexture(label: string, color: string, ink: string) {
  const [c, g] = canvas(1024, 192);
  g.fillStyle = color;
  g.fillRect(0, 0, 1024, 192);
  const r = mulberry32(label.length * 31);
  for (let i = 0; i < 5000; i++) {
    g.fillStyle = r() < 0.5 ? `rgba(255,255,255,${r() * 0.05})` : `rgba(0,0,0,${r() * 0.08})`;
    g.fillRect(r() * 1024, r() * 192, 2, 2);
  }
  g.fillStyle = ink;
  g.globalAlpha = 0.85;
  g.fillRect(40, 22, 944, 3);
  g.fillRect(40, 167, 944, 3);
  g.font = "700 84px Inter, Helvetica, Arial, sans-serif";
  g.textBaseline = "middle";
  g.fillText(label, 72, 100);
  return finish(c);
}

/** The cut edge of a closed book: a stack of pages. */
export function pagesTexture() {
  const [c, g] = canvas(256, 128);
  const r = mulberry32(3);
  g.fillStyle = "#e9dfc6";
  g.fillRect(0, 0, 256, 128);
  for (let y = 0; y < 128; y += 2) {
    g.fillStyle = `rgba(90,70,40,${0.08 + r() * 0.22})`;
    g.fillRect(0, y, 256, 1);
  }
  return finish(c);
}

/** Ruled paper for the notepad. */
export function paperTexture() {
  const [c, g] = canvas(512, 720);
  g.fillStyle = "#f1ead6";
  g.fillRect(0, 0, 512, 720);
  g.fillStyle = "rgba(70,110,170,0.35)";
  for (let y = 90; y < 720; y += 34) g.fillRect(0, y, 512, 2);
  g.fillStyle = "rgba(200,70,70,0.45)";
  g.fillRect(64, 0, 2, 720);
  g.fillStyle = "rgba(30,34,48,0.82)";
  g.font = "600 30px 'JetBrains Mono', monospace";
  ["prepare", "simulate", "ask", "then act"].forEach((t, i) => g.fillText(t, 84, 116 + i * 34));
  return finish(c);
}

/** White marble with soft grey veins. */
export function marbleTexture() {
  const S = 1024;
  const [c, g] = canvas(S, S);
  const r = mulberry32(88);
  g.fillStyle = "#eceae6";
  g.fillRect(0, 0, S, S);
  for (let i = 0; i < 26; i++) {
    let x = r() * S;
    let y = r() * S;
    let dir = r() * Math.PI * 2;
    g.strokeStyle = `rgba(70,74,88,${0.12 + r() * 0.3})`;
    g.lineWidth = 0.6 + r() * r() * 7;
    g.beginPath();
    g.moveTo(x, y);
    for (let k = 0; k < 60; k++) {
      dir += (r() - 0.5) * 0.7;
      x += Math.cos(dir) * 22;
      y += Math.sin(dir) * 22;
      g.lineTo(x, y);
    }
    g.stroke();
  }
  g.filter = "blur(3px)";
  g.drawImage(c, 0, 0);
  g.filter = "none";
  return finish(c);
}

/** Painted artwork for a board hung on the shelves: a flat colour, scuffs and a sprayed word. */
export function deckTexture(color: string, label: string, ink: string) {
  const [c, g] = canvas(1024, 256);
  const r = mulberry32(label.length * 97 + 11);
  g.fillStyle = color;
  g.fillRect(0, 0, 1024, 256);
  for (let i = 0; i < 240; i++) {
    g.strokeStyle = `rgba(${r() < 0.5 ? "255,255,255" : "0,0,0"},${r() * 0.07})`;
    g.lineWidth = 1 + r() * 2;
    const x = r() * 1024;
    const y = r() * 256;
    g.beginPath();
    g.moveTo(x, y);
    g.lineTo(x + (r() - 0.3) * 260, y + (r() - 0.5) * 16);
    g.stroke();
  }
  // two painted bands across the board
  g.globalAlpha = 0.22;
  g.fillStyle = "#ffffff";
  g.beginPath();
  g.moveTo(600, 0);
  g.lineTo(700, 0);
  g.lineTo(560, 256);
  g.lineTo(460, 256);
  g.fill();
  g.fillStyle = "#000000";
  g.beginPath();
  g.moveTo(720, 0);
  g.lineTo(760, 0);
  g.lineTo(620, 256);
  g.lineTo(580, 256);
  g.fill();
  g.globalAlpha = 1;
  if (label) {
    g.font = "900 170px Inter, Helvetica, Arial, sans-serif";
    g.textAlign = "center";
    g.textBaseline = "middle";
    g.shadowColor = ink;
    g.shadowBlur = 26;
    g.fillStyle = ink;
    g.globalAlpha = 0.9;
    g.fillText(label, 512, 134);
    g.shadowBlur = 0;
    g.globalAlpha = 0.5;
    g.fillStyle = "#ffffff";
    g.fillText(label, 506, 128);
  }
  return finish(c);
}

/** A magazine or print cover: a title over a block of colour. */
export function coverTexture(title: string, paper: string, block: string, ink: string) {
  const [c, g] = canvas(512, 680);
  g.fillStyle = paper;
  g.fillRect(0, 0, 512, 680);
  g.fillStyle = block;
  g.fillRect(40, 190, 432, 400);
  g.fillStyle = "rgba(255,255,255,0.16)";
  g.beginPath();
  g.arc(300, 420, 130, 0, Math.PI * 2);
  g.fill();
  g.fillStyle = ink;
  g.font = "900 78px Inter, Helvetica, Arial, sans-serif";
  g.fillText(title, 40, 120);
  g.font = "500 22px Inter, Helvetica, Arial, sans-serif";
  g.fillText("prepare · simulate · ask · execute", 40, 160);
  g.fillRect(40, 620, 432, 4);
  return finish(c);
}

/**
 * A strip floor: rows of boards of random length with their own tone, grain and fine gaps. Tiles in both directions.
 * `repeat` is [tiles along the boards, tiles across them].
 */
export function plankFloorSurface(repeat: [number, number]): SurfaceMaps {
  const S = 2048;
  const rows = 12;
  const rowH = S / rows;
  const [a, ga] = canvas(S, S);
  const [hgt, gh] = canvas(S / 2, S / 2);
  const r = mulberry32(1931);
  gh.fillStyle = "#b4b4b4";
  gh.fillRect(0, 0, S / 2, S / 2);
  const board = (x0: number, y0: number, len: number, seed: number) => {
    const q = mulberry32(seed);
    const hue = 24 + q() * 5;
    const light = 36 + q() * 7;
    ga.save();
    ga.beginPath();
    ga.rect(x0, y0, len, rowH);
    ga.clip();
    gh.save();
    gh.beginPath();
    gh.rect(x0 / 2, y0 / 2, len / 2, rowH / 2);
    gh.clip();
    ga.fillStyle = `hsl(${hue} ${52 + q() * 14}% ${light}%)`;
    ga.fillRect(x0, y0, len, rowH);
    const phase = q() * 9;
    const sway = 3 + q() * 9;
    for (let i = 0; i < 90; i++) {
      const y = y0 + q() * rowH;
      const dark = q() < 0.6;
      const alpha = dark ? 0.04 + q() * 0.16 : 0.03 + q() * 0.1;
      const width = 0.5 + q() * q() * 4;
      ga.strokeStyle = dark ? `rgba(54,22,6,${alpha})` : `rgba(255,196,128,${alpha})`;
      ga.lineWidth = width;
      gh.strokeStyle = dark ? `rgba(60,60,60,${alpha * 1.3})` : `rgba(225,225,225,${alpha})`;
      gh.lineWidth = Math.max(0.5, width / 2);
      ga.beginPath();
      gh.beginPath();
      for (let x = x0 - 24; x <= x0 + len + 24; x += 24) {
        const yy = y + Math.sin(x * 0.004 + phase) * sway + Math.sin(x * 0.013 + phase * 2) * 2;
        if (x === x0 - 24) {
          ga.moveTo(x, yy);
          gh.moveTo(x / 2, yy / 2);
        } else {
          ga.lineTo(x, yy);
          gh.lineTo(x / 2, yy / 2);
        }
      }
      ga.stroke();
      gh.stroke();
    }
    for (let i = 0; i < 260; i++) {
      const x = x0 + q() * len;
      const y = y0 + q() * rowH;
      ga.fillStyle = `rgba(40,16,4,${0.08 + q() * 0.16})`;
      ga.fillRect(x, y, 5 + q() * 20, 1);
    }
    // the bevelled end of the board
    ga.fillStyle = "rgba(20,8,2,0.75)";
    ga.fillRect(x0, y0, 2, rowH);
    gh.fillStyle = "#161616";
    gh.fillRect(x0 / 2, y0 / 2, 1.5, rowH / 2);
    ga.restore();
    gh.restore();
  };
  for (let row = 0; row < rows; row++) {
    const y0 = row * rowH;
    const lengths: number[] = [];
    let total = 0;
    while (total < S - 420) {
      const len = 420 + r() * 620;
      lengths.push(len);
      total += len;
    }
    lengths.push(S - total);
    let x = -r() * 400;
    lengths.forEach((len, i) => {
      const seed = row * 97 + i * 13 + 5;
      board(x, y0, len, seed);
      board(x + S, y0, len, seed);
      x += len;
    });
    ga.fillStyle = "rgba(18,8,2,0.8)";
    ga.fillRect(0, y0 - 1, S, 2.5);
    gh.fillStyle = "#121212";
    gh.fillRect(0, y0 / 2 - 0.75, S / 2, 1.5);
  }
  const maps = surface(a, hgt, { bump: 1.4, rough: [0.24, 0.5], repeat });
  // a quarter turn: the boards run along the mesh's v axis
  for (const tex of Object.values(maps)) tex.rotation = Math.PI / 2;
  return maps;
}

/** One fern frond on a transparent ground: a rachis with paired leaflets that shorten towards the tip. */
export function frondTexture() {
  const [c, g] = canvas(256, 1024);
  g.translate(128, 1010);
  g.strokeStyle = "#3f6b2a";
  g.lineWidth = 5;
  g.beginPath();
  g.moveTo(0, 0);
  g.lineTo(0, -990);
  g.stroke();
  const pairs = 34;
  for (let i = 0; i < pairs; i++) {
    const t = i / (pairs - 1);
    const y = -60 - t * 925;
    const len = 118 * Math.sin(Math.PI * Math.pow(0.08 + t * 0.92, 0.62)) + 6;
    for (const s of [-1, 1]) {
      g.save();
      g.translate(0, y);
      g.rotate(s * (1.05 + t * 0.25));
      g.fillStyle = `hsl(${96 + (i % 3) * 5} ${58 + (i % 4) * 4}% ${30 + ((i * 7) % 5) * 3}%)`;
      g.beginPath();
      g.moveTo(0, 0);
      g.quadraticCurveTo(-13, -len * 0.5, 0, -len);
      g.quadraticCurveTo(15, -len * 0.45, 0, 0);
      g.fill();
      g.strokeStyle = "rgba(190,230,140,0.35)";
      g.lineWidth = 1.5;
      g.beginPath();
      g.moveTo(0, 0);
      g.lineTo(0, -len * 0.9);
      g.stroke();
      g.restore();
    }
  }
  return finish(c);
}

/** A vertical falloff, bright at the top edge, for the wash a shelf light leaves on the panel below it. */
export function washTexture() {
  const [c, g] = canvas(8, 256);
  const grad = g.createLinearGradient(0, 0, 0, 256);
  grad.addColorStop(0, "rgba(255,255,255,1)");
  grad.addColorStop(0.08, "rgba(255,255,255,0.62)");
  grad.addColorStop(0.35, "rgba(255,255,255,0.2)");
  grad.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grad;
  g.fillRect(0, 0, 8, 256);
  return finish(c);
}

/** Cut pile: a pale speckle that multiplies the rug's colour, with soft patches where the pile lies another way. */
export function pileTexture(repeat: [number, number]) {
  const S = 512;
  const [c, g] = canvas(S, S);
  const r = mulberry32(404);
  const img = g.createImageData(S, S);
  for (let i = 0; i < img.data.length; i += 4) {
    const v = 178 + r() * 77;
    img.data[i] = img.data[i + 1] = img.data[i + 2] = v;
    img.data[i + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  for (let i = 0; i < 40; i++) {
    const x = r() * S;
    const y = r() * S;
    const rad = 40 + r() * 110;
    const grad = g.createRadialGradient(x, y, 0, x, y, rad);
    const tone = r() < 0.5 ? "0,0,0" : "255,255,255";
    grad.addColorStop(0, `rgba(${tone},${0.05 + r() * 0.07})`);
    grad.addColorStop(1, `rgba(${tone},0)`);
    g.fillStyle = grad;
    for (const [ox, oy] of [[0, 0], [S, 0], [-S, 0], [0, S], [0, -S]]) g.fillRect(x + ox - rad, y + oy - rad, rad * 2, rad * 2);
  }
  return finish(c, { repeat });
}
