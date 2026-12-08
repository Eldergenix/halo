import { useMemo, type ReactNode } from "react";
import { RoundedBox } from "@react-three/drei";
import * as THREE from "three";
import { Moulding } from "./Joinery";
import { ROOM } from "./layout";
import { coverTexture, deckTexture, frondTexture, washTexture, type SurfaceMaps } from "./textures";

const COUNTER = 0.9;
const SHELVES = [1.34, 1.78, 2.2] as const;
const SHELF_THICKNESS = 0.045;
const CABINET_DEPTH = 0.52;
const SHELF_DEPTH = 0.33;
const BACK = ROOM.back;
/** Heights things stand on, bottom to top: the counter, then each shelf. */
const LEVELS = [COUNTER, ...SHELVES.map((y) => y + SHELF_THICKNESS / 2)] as const;
const STAND_Z = BACK + SHELF_DEPTH * 0.5;

type Vec3 = [number, number, number];

/** One run of built-in joinery: panelled cabinets, a counter, shelves and a light under each shelf. */
function Bay({ x0, x1, paint, wash, children }: { x0: number; x1: number; paint: THREE.Material; wash: THREE.Texture; children?: ReactNode }) {
  const width = x1 - x0;
  const centre = (x0 + x1) / 2;
  const doors = Math.max(1, Math.round(width / 0.8));
  const doorWidth = (width - 0.04) / doors;
  const doorHeight = COUNTER - 0.16;
  const edge = { radius: 0.006, smoothness: 3 } as const;
  return (
    <group>
      {/* recessed plinth, carcass, counter */}
      <mesh position={[centre, 0.05, BACK + CABINET_DEPTH / 2 - 0.035]} material={paint} receiveShadow>
        <boxGeometry args={[width, 0.1, CABINET_DEPTH - 0.07]} />
      </mesh>
      <mesh position={[centre, 0.1 + doorHeight / 2, BACK + CABINET_DEPTH / 2 - 0.012]} material={paint} castShadow receiveShadow>
        <boxGeometry args={[width, doorHeight, CABINET_DEPTH - 0.024]} />
      </mesh>
      <RoundedBox args={[width + 0.016, 0.045, CABINET_DEPTH + 0.03]} {...edge} position={[centre, COUNTER - 0.0225, BACK + CABINET_DEPTH / 2 + 0.008]} material={paint} castShadow receiveShadow />
      {Array.from({ length: doors }, (_, i) => {
        const x = x0 + 0.02 + doorWidth * (i + 0.5);
        return (
          <group key={i} position={[x, 0.1 + doorHeight / 2, BACK + CABINET_DEPTH - 0.024]}>
            <RoundedBox args={[doorWidth - 0.005, doorHeight - 0.006, 0.022]} radius={0.003} smoothness={2} position={[0, 0, 0.011]} material={paint} castShadow receiveShadow />
            <group position={[0, 0, 0.022]}>
              <Moulding w={doorWidth - 0.13} h={doorHeight - 0.15} material={paint} strip={0.034} />
            </group>
          </group>
        );
      })}
      {/* uprights and the panel the shelves hang on */}
      {[x0 + 0.03, x1 - 0.03].map((x) => (
        <RoundedBox key={x} args={[0.06, 2.5 - COUNTER, SHELF_DEPTH + 0.03]} {...edge} position={[x, (COUNTER + 2.5) / 2, BACK + (SHELF_DEPTH + 0.03) / 2]} material={paint} castShadow receiveShadow />
      ))}
      <mesh position={[centre, (COUNTER + 2.5) / 2, BACK + 0.006]} material={paint} receiveShadow>
        <boxGeometry args={[width - 0.1, 2.5 - COUNTER, 0.012]} />
      </mesh>
      {SHELVES.map((y) => {
        const under = y - SHELF_THICKNESS / 2;
        return (
          <group key={y}>
            <RoundedBox args={[width - 0.12, SHELF_THICKNESS, SHELF_DEPTH]} {...edge} position={[centre, y, BACK + SHELF_DEPTH / 2]} material={paint} castShadow receiveShadow />
            {/* an aluminium channel with a diffuser, then the wash it leaves on the panel and the shelf below */}
            <mesh position={[centre, under - 0.006, BACK + 0.075]}>
              <boxGeometry args={[width - 0.18, 0.012, 0.018]} />
              <meshStandardMaterial color="#aeb4c2" metalness={0.9} roughness={0.35} />
            </mesh>
            <mesh position={[centre, under - 0.0125, BACK + 0.075]} rotation={[Math.PI / 2, 0, 0]}>
              <planeGeometry args={[width - 0.2, 0.012]} />
              <meshBasicMaterial color={[5.5, 6.2, 8]} toneMapped={false} />
            </mesh>
            <mesh position={[centre, under - 0.19, BACK + 0.0135]}>
              <planeGeometry args={[width - 0.14, 0.38]} />
              <meshBasicMaterial map={wash} color={[0.26, 0.42, 1.2]} transparent blending={THREE.AdditiveBlending} depthWrite={false} toneMapped={false} />
            </mesh>
            <rectAreaLight
              position={[centre, under - 0.014, BACK + 0.08]}
              rotation={[-Math.PI / 2 + 0.3, 0, 0]}
              width={width - 0.2}
              height={0.03}
              color="#d6e2ff"
              intensity={14}
            />
          </group>
        );
      })}
      {children}
    </group>
  );
}

/** A board shown face-out on two pegs. */
function Deck({ position, tilt = 0, map }: { position: Vec3; tilt?: number; map: THREE.Texture }) {
  const length = 0.78;
  const width = 0.2;
  const { geometry, art } = useMemo(() => {
    const r = width / 2;
    const shape = new THREE.Shape();
    shape.moveTo(-length / 2 + r, -r);
    shape.lineTo(length / 2 - r, -r);
    shape.absarc(length / 2 - r, 0, r, -Math.PI / 2, Math.PI / 2, false);
    shape.lineTo(-length / 2 + r, r);
    shape.absarc(-length / 2 + r, 0, r, Math.PI / 2, (Math.PI * 3) / 2, false);
    const geo = new THREE.ExtrudeGeometry(shape, { depth: 0.011, bevelEnabled: true, bevelSize: 0.002, bevelThickness: 0.002, curveSegments: 24 });
    // the nose and tail kick up
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const over = Math.max(0, Math.abs(pos.getX(i)) - length * 0.3);
      pos.setZ(i, pos.getZ(i) + over * over * 2.2);
    }
    geo.computeVertexNormals();
    const tex = map.clone();
    tex.repeat.set(1 / length, 1 / width);
    tex.offset.set(0.5, 0.5);
    tex.needsUpdate = true;
    return { geometry: geo, art: tex };
  }, [map]);
  return (
    <group position={position} rotation={[-0.12, 0, tilt]}>
      <mesh geometry={geometry} position={[0, width / 2 + 0.02, 0]} castShadow receiveShadow>
        <meshPhysicalMaterial map={art} roughness={0.45} clearcoat={0.4} clearcoatRoughness={0.3} />
      </mesh>
      {[-0.16, 0.16].map((x) => (
        <mesh key={x} position={[x, 0.03, -0.012]} castShadow>
          <boxGeometry args={[0.016, 0.06, 0.03]} />
          <meshStandardMaterial color="#b98a55" roughness={0.6} />
        </mesh>
      ))}
    </group>
  );
}

const SPINES = ["#e9e4d8", "#c8402f", "#1d1d1f", "#e2b33a", "#2f6f5e", "#f2f0ea", "#d86a2b", "#3b3f8f", "#111111"] as const;

/** Books standing in a row (upright) or lying in a pile. */
function BookRun({ position, count, seed, lying = false }: { position: Vec3; count: number; seed: number; lying?: boolean }) {
  const books = useMemo(() => {
    let a = seed * 7919 + 13;
    const r = () => ((a = (a * 1664525 + 1013904223) >>> 0) / 4294967296);
    let cursor = 0;
    return Array.from({ length: count }, (_, i) => {
      const thick = 0.018 + r() * 0.024;
      const tall = lying ? 0.2 + r() * 0.05 : 0.19 + r() * 0.07;
      const at = cursor + thick / 2;
      cursor += thick + 0.0008;
      return { thick, tall, at, deep: 0.14 + r() * 0.03, turn: (r() - 0.5) * (lying ? 0.3 : 0.02), color: SPINES[(i * 4 + seed) % SPINES.length] };
    });
  }, [count, seed, lying]);
  return (
    <group position={position}>
      {books.map((b, i) => (
        <mesh
          key={i}
          position={lying ? [0, b.at, 0] : [b.at, b.tall / 2, 0]}
          rotation={lying ? [0, b.turn, 0] : [0, 0, b.turn]}
          castShadow
          receiveShadow
        >
          <boxGeometry args={lying ? [b.tall, b.thick, b.deep] : [b.thick, b.tall, b.deep]} />
          <meshStandardMaterial color={b.color} roughness={0.7} />
        </mesh>
      ))}
    </group>
  );
}

function Framed({ position, size, map, wood }: { position: Vec3; size: [number, number]; map?: THREE.Texture; wood: SurfaceMaps }) {
  const [w, h] = size;
  return (
    <group position={position} rotation={[-0.1, 0, 0]}>
      <mesh position={[0, h / 2, 0]} castShadow receiveShadow>
        <boxGeometry args={[w, h, 0.028]} />
        <meshStandardMaterial {...wood} color="#c79a6b" />
      </mesh>
      <mesh position={[0, h / 2, 0.0145]}>
        <planeGeometry args={[w - 0.04, h - 0.04]} />
        <meshStandardMaterial map={map} color={map ? "#ffffff" : "#efe9dc"} roughness={0.85} />
      </mesh>
    </group>
  );
}

function Magazine({ position, map, turn = 0 }: { position: Vec3; map: THREE.Texture; turn?: number }) {
  return (
    <group position={position} rotation={[0, turn, 0]}>
      <mesh position={[0, 0.14, 0]} rotation={[-0.2, 0, 0]} castShadow>
        <boxGeometry args={[0.2, 0.27, 0.004]} />
        <meshStandardMaterial map={map} roughness={0.5} />
      </mesh>
      <mesh position={[0, 0.045, -0.045]} rotation={[0.5, 0, 0]}>
        <boxGeometry args={[0.1, 0.1, 0.003]} />
        <meshPhysicalMaterial color="#ffffff" transparent opacity={0.22} roughness={0.05} clearcoat={1} depthWrite={false} />
      </mesh>
    </group>
  );
}

function Turntable({ position, wood }: { position: Vec3; wood: SurfaceMaps }) {
  return (
    <group position={position}>
      <mesh position={[0, 0.03, 0]} castShadow receiveShadow>
        <boxGeometry args={[0.44, 0.06, 0.35]} />
        <meshPhysicalMaterial {...wood} color="#b5744a" clearcoat={0.4} />
      </mesh>
      <mesh position={[-0.05, 0.067, 0]} castShadow>
        <cylinderGeometry args={[0.15, 0.15, 0.014, 64]} />
        <meshStandardMaterial color="#0c0c0e" roughness={0.35} metalness={0.2} />
      </mesh>
      <mesh position={[-0.05, 0.0745, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[0.05, 32]} />
        <meshStandardMaterial color="#d86a2b" roughness={0.6} />
      </mesh>
      <mesh position={[0.15, 0.085, 0.01]} rotation={[Math.PI / 2, 0, 0.32]} castShadow>
        <cylinderGeometry args={[0.004, 0.004, 0.22, 12]} />
        <meshStandardMaterial color="#c9ccd2" metalness={1} roughness={0.25} />
      </mesh>
      <mesh position={[0, 0.115, 0]}>
        <boxGeometry args={[0.44, 0.1, 0.35]} />
        <meshPhysicalMaterial color="#ffffff" transparent opacity={0.16} roughness={0.04} clearcoat={1} depthWrite={false} />
      </mesh>
    </group>
  );
}

function CapOnStand({ position }: { position: Vec3 }) {
  return (
    <group position={position}>
      <mesh position={[0, 0.005, 0]} castShadow>
        <cylinderGeometry args={[0.05, 0.05, 0.01, 32]} />
        <meshStandardMaterial color="#101014" metalness={0.6} roughness={0.4} />
      </mesh>
      <mesh position={[0, 0.13, 0]} castShadow>
        <cylinderGeometry args={[0.005, 0.005, 0.25, 12]} />
        <meshStandardMaterial color="#101014" metalness={0.6} roughness={0.4} />
      </mesh>
      <mesh position={[0, 0.25, 0]} castShadow>
        <sphereGeometry args={[0.092, 40, 20, 0, Math.PI * 2, 0, Math.PI / 2]} />
        <meshStandardMaterial color="#15161a" roughness={0.9} />
      </mesh>
      <mesh position={[0, 0.252, 0.11]} rotation={[0.12, 0, 0]} scale={[1, 0.08, 0.9]} castShadow>
        <cylinderGeometry args={[0.085, 0.085, 0.1, 40]} />
        <meshStandardMaterial color="#15161a" roughness={0.9} />
      </mesh>
    </group>
  );
}

/** A fern in a glazed pot: flat fronds cut out by their texture, arching outwards. */
function Fern({ position }: { position: Vec3 }) {
  const map = useMemo(frondTexture, []);
  const frond = useMemo(() => {
    const geo = new THREE.PlaneGeometry(0.13, 1, 4, 14);
    geo.translate(0, 0.5, 0);
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const t = pos.getY(i);
      const u = pos.getX(i) / 0.065;
      pos.setZ(i, -t * t * 0.42 + u * u * 0.012);
    }
    geo.computeVertexNormals();
    return geo;
  }, []);
  const fronds = useMemo(() => {
    let a = 77;
    const r = () => ((a = (a * 1664525 + 1013904223) >>> 0) / 4294967296);
    return Array.from({ length: 26 }, (_, i) => ({
      yaw: (i / 26) * Math.PI * 2 * 2.6 + r(),
      lean: -(0.18 + r() * 0.75 + (i % 3) * 0.12),
      length: 0.26 + r() * 0.2,
    }));
  }, []);
  return (
    <group position={position}>
      <mesh position={[0, 0.07, 0]} castShadow receiveShadow>
        <cylinderGeometry args={[0.085, 0.07, 0.14, 48]} />
        <meshPhysicalMaterial color="#eceff2" roughness={0.25} clearcoat={0.8} clearcoatRoughness={0.15} />
      </mesh>
      <mesh position={[0, 0.132, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[0.08, 32]} />
        <meshStandardMaterial color="#241a12" roughness={1} />
      </mesh>
      {fronds.map((f, i) => (
        <group key={i} position={[0, 0.13, 0]} rotation={[0, f.yaw, 0]}>
          <mesh geometry={frond} rotation={[f.lean, 0, 0]} scale={[f.length / 0.42, f.length, f.length]} castShadow>
            <meshStandardMaterial map={map} alphaTest={0.45} side={THREE.DoubleSide} roughness={0.55} />
          </mesh>
        </group>
      ))}
    </group>
  );
}

/** A small complete board: deck, trucks and wheels. */
function Cruiser({ position, turn = 0, scale = 1 }: { position: Vec3; turn?: number; scale?: number }) {
  return (
    <group position={position} rotation={[0, turn, 0]} scale={scale}>
      <RoundedBox args={[0.46, 0.009, 0.13]} radius={0.004} smoothness={3} position={[0, 0.052, 0]} castShadow receiveShadow>
        <meshPhysicalMaterial color="#e9e6df" roughness={0.4} clearcoat={0.5} />
      </RoundedBox>
      {[-0.14, 0.14].map((x) => (
        <group key={x} position={[x, 0, 0]}>
          <mesh position={[0, 0.036, 0]} castShadow>
            <boxGeometry args={[0.03, 0.022, 0.1]} />
            <meshStandardMaterial color="#b9bdc6" metalness={1} roughness={0.3} />
          </mesh>
          {[-0.058, 0.058].map((z) => (
            <mesh key={z} position={[0, 0.024, z]} rotation={[Math.PI / 2, 0, 0]} castShadow>
              <cylinderGeometry args={[0.024, 0.024, 0.026, 24]} />
              <meshStandardMaterial color="#1b1c20" roughness={0.6} />
            </mesh>
          ))}
        </group>
      ))}
    </group>
  );
}

function ShelfMug({ position }: { position: Vec3 }) {
  const glaze = { color: "#f1efe9", roughness: 0.25, clearcoat: 0.9, clearcoatRoughness: 0.1 } as const;
  return (
    <group position={position}>
      <mesh position={[0, 0.045, 0]} castShadow>
        <cylinderGeometry args={[0.037, 0.034, 0.09, 40]} />
        <meshPhysicalMaterial {...glaze} />
      </mesh>
      <mesh position={[0.045, 0.045, 0]} castShadow>
        <torusGeometry args={[0.024, 0.006, 10, 28]} />
        <meshPhysicalMaterial {...glaze} />
      </mesh>
      <mesh position={[0, 0.047, 0.0372]}>
        <circleGeometry args={[0.014, 20]} />
        <meshStandardMaterial color="#d8362f" roughness={0.6} />
      </mesh>
    </group>
  );
}

/** A knot of blue glass on a small plinth. */
function GlassKnot({ position }: { position: Vec3 }) {
  return (
    <group position={position}>
      <mesh position={[0, 0.07, 0]} rotation={[0.4, 0.3, 0]} castShadow>
        <torusKnotGeometry args={[0.038, 0.014, 160, 20, 2, 3]} />
        <meshPhysicalMaterial color="#56b9ff" roughness={0.04} clearcoat={1} clearcoatRoughness={0.03} transparent opacity={0.82} emissive="#1a6bd8" emissiveIntensity={0.25} />
      </mesh>
    </group>
  );
}

/** A frameless mirror leaning on a wire easel. */
function EaselMirror({ position, turn = 0 }: { position: Vec3; turn?: number }) {
  return (
    <group position={position} rotation={[0, turn, 0]}>
      <RoundedBox args={[0.2, 0.24, 0.006]} radius={0.002} smoothness={2} position={[0, 0.125, 0]} rotation={[-0.24, 0, 0]} castShadow>
        <meshStandardMaterial color="#dfe6f5" metalness={1} roughness={0.04} />
      </RoundedBox>
      <mesh position={[0, 0.1, -0.055]} rotation={[0.42, 0, 0]} castShadow>
        <cylinderGeometry args={[0.003, 0.003, 0.22, 8]} />
        <meshStandardMaterial color="#c9ccd2" metalness={1} roughness={0.25} />
      </mesh>
    </group>
  );
}

/** A pyramid of polished steel balls. */
function SteelBalls({ position }: { position: Vec3 }) {
  const r = 0.021;
  const spots: Vec3[] = [
    [-r, r, -r * 0.6], [r, r, -r * 0.6], [0, r, r * 1.15], [-r * 2, r, r * 1.15], [r * 2, r, r * 1.15],
    [0, r * 2.6, r * 0.1], [-r, r * 2.6, r * 1.3], [r, r * 2.6, r * 1.3], [0, r * 4.15, r * 0.9],
  ];
  return (
    <group position={position}>
      {spots.map((p, i) => (
        <mesh key={i} position={p} castShadow>
          <sphereGeometry args={[r, 24, 16]} />
          <meshStandardMaterial color="#e6e9ee" metalness={1} roughness={0.06} />
        </mesh>
      ))}
    </group>
  );
}

/** A lacquered red block with a pair of white earbuds beside it. */
function BlockAndBuds({ position }: { position: Vec3 }) {
  return (
    <group position={position}>
      <RoundedBox args={[0.2, 0.02, 0.12]} radius={0.005} smoothness={3} position={[0, 0.01, 0]} castShadow receiveShadow>
        <meshPhysicalMaterial color="#b3202a" roughness={0.3} clearcoat={0.8} />
      </RoundedBox>
      <mesh position={[-0.03, 0.06, -0.01]} rotation={[0, 0, 0.5]} castShadow>
        <boxGeometry args={[0.03, 0.1, 0.05]} />
        <meshStandardMaterial color="#8d7350" metalness={0.8} roughness={0.35} />
      </mesh>
      {[0.16, 0.2].map((x, i) => (
        <mesh key={x} position={[x, 0.012, 0.03 - i * 0.03]} rotation={[Math.PI / 2, 0, i * 0.8]} castShadow>
          <capsuleGeometry args={[0.011, 0.016, 6, 14]} />
          <meshPhysicalMaterial color="#f6f6f4" roughness={0.2} clearcoat={1} />
        </mesh>
      ))}
    </group>
  );
}

/** A deep frame holding a pair of wheels on a pale mount. */
function WheelBox({ position, wood }: { position: Vec3; wood: SurfaceMaps }) {
  const w = 0.3;
  const h = 0.3;
  return (
    <group position={position} rotation={[-0.06, 0, 0]}>
      {[
        [0, h - 0.011, w, 0.022],
        [0, 0.011, w, 0.022],
        [-w / 2 + 0.011, h / 2, 0.022, h],
        [w / 2 - 0.011, h / 2, 0.022, h],
      ].map(([x, y, sx, sy], i) => (
        <mesh key={i} position={[x, y, 0]} castShadow receiveShadow>
          <boxGeometry args={[sx, sy, 0.06]} />
          <meshPhysicalMaterial {...wood} color="#a8744c" clearcoat={0.3} />
        </mesh>
      ))}
      <mesh position={[0, h / 2, -0.024]}>
        <planeGeometry args={[w - 0.03, h - 0.03]} />
        <meshStandardMaterial color="#ece6d8" roughness={0.9} />
      </mesh>
      {[0.2, 0.1].map((y, i) => (
        <group key={y} position={[i ? 0.03 : -0.01, y, -0.008]} rotation={[Math.PI / 2, 0, 0]}>
          <mesh castShadow>
            <cylinderGeometry args={[0.028, 0.028, 0.03, 32]} />
            <meshPhysicalMaterial color="#f0a02c" roughness={0.3} clearcoat={0.7} />
          </mesh>
          <mesh position={[0, 0.0155, 0]}>
            <cylinderGeometry args={[0.011, 0.011, 0.002, 20]} />
            <meshStandardMaterial color="#d9dbe0" metalness={1} roughness={0.2} />
          </mesh>
        </group>
      ))}
    </group>
  );
}

/** The joinery along the back wall, either side of the window, and what stands on it, laid out after the reference photo. */
export function Shelving({ paint, wood, bays }: { paint: THREE.Material; wood: SurfaceMaps; bays: readonly [readonly [number, number], readonly [number, number]] }) {
  const art = useMemo(
    () => ({
      orange: deckTexture("#f0a23c", "NYC", "#3f8ff0"),
      teal: deckTexture("#35bfae", "", "#ffffff"),
      red: deckTexture("#b9484c", "", "#ffffff"),
      black: deckTexture("#1b1c21", "", "#ffffff"),
      issue: coverTexture("SIGNOFF", "#f3efe6", "#d8452e", "#141414"),
      style: coverTexture("ask first.", "#f5f5f2", "#1f2a44", "#141414"),
      print: coverTexture("NY", "#dfe7f2", "#2f6fe0", "#1b3fb0"),
      sketch: coverTexture("plan", "#f4efe2", "#c9b79a", "#2a2a2a"),
    }),
    [],
  );
  const wash = useMemo(washTexture, []);
  const [[a0, a1], [b0, b1]] = bays;
  /** A point along a bay, as a fraction of its width. */
  const along = (x0: number, x1: number, f: number) => x0 + (x1 - x0) * f;
  const a = (f: number) => along(a0 + 0.1, a1 - 0.1, f);
  const b = (f: number) => along(b0 + 0.1, b1 - 0.1, f);
  const front = BACK + 0.24;
  return (
    <group>
      <Bay x0={a0} x1={a1} paint={paint} wash={wash}>
        {/* over the top shelf */}
        <Deck position={[a(0.16), LEVELS[3], STAND_Z]} map={art.black} tilt={0.015} />
        <Deck position={[a(0.76), LEVELS[3], STAND_Z]} map={art.red} tilt={-0.02} />
        {/* upper shelf */}
        <BookRun position={[a(0.1), LEVELS[2], STAND_Z]} count={7} seed={2} />
        <Cruiser position={[a(0.16), LEVELS[2], STAND_Z + 0.09]} turn={0.1} scale={0.55} />
        <Framed position={[a(0.36), LEVELS[2], STAND_Z - 0.04]} size={[0.26, 0.28]} wood={wood} />
        <ShelfMug position={[a(0.5), LEVELS[2], STAND_Z]} />
        <Deck position={[a(0.8), LEVELS[2], STAND_Z]} map={art.teal} />
        {/* middle shelf */}
        <Framed position={[a(0.08), LEVELS[1], STAND_Z - 0.05]} size={[0.24, 0.32]} map={art.print} wood={wood} />
        <Framed position={[a(0.18), LEVELS[1], STAND_Z]} size={[0.15, 0.19]} map={art.sketch} wood={wood} />
        <Cruiser position={[a(0.13), LEVELS[1], STAND_Z + 0.1]} turn={-0.08} />
        <GlassKnot position={[a(0.34), LEVELS[1], STAND_Z + 0.04]} />
        <EaselMirror position={[a(0.53), LEVELS[1], STAND_Z + 0.02]} turn={0.25} />
        <Magazine position={[a(0.75), LEVELS[1], STAND_Z]} map={art.style} turn={-0.1} />
        <CapOnStand position={[a(0.97), LEVELS[1], STAND_Z]} />
        {/* counter */}
        <BlockAndBuds position={[a(0.1), LEVELS[0], front]} />
        <Cruiser position={[a(0.36), LEVELS[0], front + 0.02]} turn={0.06} scale={1.25} />
        <BookRun position={[a(0.58), LEVELS[0], BACK + 0.2]} count={6} seed={5} />
        <SteelBalls position={[a(0.68), LEVELS[0], front + 0.04]} />
        <Turntable position={[a(0.9), LEVELS[0], BACK + 0.26]} wood={wood} />
      </Bay>
      <Bay x0={b0} x1={b1} paint={paint} wash={wash}>
        <Deck position={[b(0.5), LEVELS[2], STAND_Z]} map={art.orange} tilt={0.03} />
        <Magazine position={[b(0.22), LEVELS[1], STAND_Z]} map={art.issue} turn={0.1} />
        <WheelBox position={[b(0.75), LEVELS[1], STAND_Z - 0.02]} wood={wood} />
        <BookRun position={[b(0.25), LEVELS[0], front]} count={6} seed={4} lying />
        <Fern position={[b(0.8), LEVELS[0], BACK + 0.26]} />
      </Bay>
    </group>
  );
}
