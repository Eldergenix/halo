import { useMemo } from "react";
import { RoundedBox } from "@react-three/drei";
import * as THREE from "three";
import { Desk } from "./Desk";
import { Books, Mug, Notepad, Steam } from "./DeskProps";
import { BlobRug, MarbleBlock, PlyChair } from "./Furniture";
import { Moulding } from "./Joinery";
import { BLUE, DESK, DESK_TOP, ROOM, WINDOW } from "./layout";
import { Shelving } from "./Shelving";
import { grainNormal, pileTexture, plankFloorSurface, woodSurface } from "./textures";
import { Winter } from "./Winter";

const WALL = 0.14;
const PORTAL_DEPTH = 0.6;
const BULKHEAD = 2.5;
const WINDOW_LEFT = WINDOW.x - WINDOW.width / 2;
const WINDOW_RIGHT = WINDOW.x + WINDOW.width / 2;
const JAMB = 0.12;
/** Joinery runs either side of the window portal. */
const BAYS = [
  [-ROOM.halfWidth, WINDOW_LEFT - JAMB],
  [WINDOW_RIGHT + JAMB, ROOM.halfWidth],
] as const;

/** A stepped cornice along the top of a wall facing +z, centred on x = 0. */
function Cornice({ length, top, paint }: { length: number; top: number; paint: THREE.Material }) {
  const steps = [
    [0.05, 0.13],
    [0.05, 0.085],
    [0.04, 0.04],
  ] as const;
  let y = top;
  return (
    <group>
      {steps.map(([h, d], i) => {
        y -= h;
        return (
          <RoundedBox key={i} args={[length, h, d]} radius={0.012} smoothness={3} position={[0, y + h / 2, d / 2]} material={paint} castShadow />
        );
      })}
    </group>
  );
}

/** Wainscot panels, a chair rail, tall panels above it, a skirting and a cornice, for one stretch of wall facing +z. */
function PanelledRun({ length, paint }: { length: number; paint: THREE.Material }) {
  const count = Math.max(1, Math.round(length / 1.25));
  const pitch = length / count;
  return (
    <group>
      {Array.from({ length: count }, (_, i) => {
        const x = -length / 2 + pitch * (i + 0.5);
        return (
          <group key={i} position={[x, 0, 0]}>
            <group position={[0, 0.54, 0]}>
              <Moulding w={pitch - 0.26} h={0.5} material={paint} />
            </group>
            <group position={[0, 1.7, 0]}>
              <Moulding w={pitch - 0.26} h={1.34} material={paint} />
            </group>
          </group>
        );
      })}
      <RoundedBox args={[length, 0.16, 0.022]} radius={0.008} smoothness={3} position={[0, 0.08, 0.011]} material={paint} receiveShadow />
      <RoundedBox args={[length, 0.03, 0.03]} radius={0.01} smoothness={3} position={[0, 0.175, 0.012]} material={paint} />
      <RoundedBox args={[length, 0.055, 0.032]} radius={0.012} smoothness={3} position={[0, 0.93, 0.014]} material={paint} castShadow />
      <Cornice length={length} top={ROOM.height} paint={paint} />
    </group>
  );
}

function Shell({ paint }: { paint: THREE.Material }) {
  const depth = ROOM.front - ROOM.back;
  const midZ = (ROOM.front + ROOM.back) / 2;
  const windowHeight = WINDOW.top - WINDOW.bottom;
  const backZ = ROOM.back - WALL / 2;
  const edge = { radius: 0.008, smoothness: 3 } as const;
  return (
    <group>
      {/* back wall, built round the window */}
      <mesh position={[(WINDOW_LEFT - ROOM.halfWidth) / 2, ROOM.height / 2, backZ]} material={paint} receiveShadow>
        <boxGeometry args={[WINDOW_LEFT + ROOM.halfWidth, ROOM.height, WALL]} />
      </mesh>
      <mesh position={[(WINDOW_RIGHT + ROOM.halfWidth) / 2, ROOM.height / 2, backZ]} material={paint} receiveShadow>
        <boxGeometry args={[ROOM.halfWidth - WINDOW_RIGHT, ROOM.height, WALL]} />
      </mesh>
      <mesh position={[WINDOW.x, WINDOW.bottom / 2, backZ]} material={paint}>
        <boxGeometry args={[WINDOW.width, WINDOW.bottom, WALL]} />
      </mesh>
      <mesh position={[WINDOW.x, (WINDOW.top + ROOM.height) / 2, backZ]} material={paint}>
        <boxGeometry args={[WINDOW.width, ROOM.height - WINDOW.top, WALL]} />
      </mesh>
      {/* side walls, the wall behind the camera, and the ceiling */}
      {[-1, 1].map((s) => (
        <group key={s}>
          <mesh position={[s * (ROOM.halfWidth + WALL / 2), ROOM.height / 2, midZ]} material={paint} receiveShadow>
            <boxGeometry args={[WALL, ROOM.height, depth]} />
          </mesh>
          <group position={[s * ROOM.halfWidth, 0, midZ]} rotation={[0, (-s * Math.PI) / 2, 0]}>
            <PanelledRun length={depth} paint={paint} />
          </group>
        </group>
      ))}
      <mesh position={[0, ROOM.height / 2, ROOM.front + WALL / 2]} material={paint}>
        <boxGeometry args={[ROOM.halfWidth * 2, ROOM.height, WALL]} />
      </mesh>
      <mesh position={[0, ROOM.height + 0.02, midZ]} receiveShadow>
        <boxGeometry args={[ROOM.halfWidth * 2, 0.04, depth]} />
        <meshStandardMaterial color="#c6cff2" roughness={0.9} emissive="#7f8fd8" emissiveIntensity={0.22} />
      </mesh>
      {/* bulkhead over the joinery, with its own cornice */}
      <mesh position={[0, (BULKHEAD + ROOM.height) / 2, ROOM.back + 0.19]} material={paint} castShadow receiveShadow>
        <boxGeometry args={[ROOM.halfWidth * 2, ROOM.height - BULKHEAD, 0.38]} />
      </mesh>
      <group position={[0, 0, ROOM.back + 0.38]}>
        <Cornice length={ROOM.halfWidth * 2} top={ROOM.height} paint={paint} />
      </group>
      {/* the portal round the window, its seat, and the glazing bars */}
      {[WINDOW_LEFT - JAMB / 2, WINDOW_RIGHT + JAMB / 2].map((x) => (
        <RoundedBox key={x} args={[JAMB, BULKHEAD, PORTAL_DEPTH]} {...edge} position={[x, BULKHEAD / 2, ROOM.back + PORTAL_DEPTH / 2]} material={paint} castShadow receiveShadow />
      ))}
      <RoundedBox args={[WINDOW.width + JAMB * 2, BULKHEAD - WINDOW.top, PORTAL_DEPTH]} {...edge} position={[WINDOW.x, (WINDOW.top + BULKHEAD) / 2, ROOM.back + PORTAL_DEPTH / 2]} material={paint} castShadow />
      <RoundedBox args={[WINDOW.width, WINDOW.bottom, PORTAL_DEPTH - 0.06]} {...edge} position={[WINDOW.x, WINDOW.bottom / 2, ROOM.back + PORTAL_DEPTH / 2 - 0.03]} material={paint} castShadow receiveShadow />
      {[WINDOW_LEFT + 0.02, WINDOW.x, WINDOW_RIGHT - 0.02].map((x) => (
        <RoundedBox key={x} args={[0.04, windowHeight, 0.05]} radius={0.006} smoothness={2} position={[x, WINDOW.bottom + windowHeight / 2, ROOM.back - 0.04]} material={paint} castShadow />
      ))}
      {[WINDOW.bottom + 0.02, WINDOW.bottom + windowHeight * 0.7, WINDOW.top - 0.02].map((y) => (
        <RoundedBox key={y} args={[WINDOW.width, 0.04, 0.05]} radius={0.006} smoothness={2} position={[WINDOW.x, y, ROOM.back - 0.04]} material={paint} castShadow />
      ))}
    </group>
  );
}

const TRACK = { y: ROOM.height - 0.03, heads: [-1.6, -1.15, -0.7, -0.25, 0.2, 0.65, 1.1, 1.55] } as const;

/** A ceiling track with small spot heads; four of them carry the real lights. */
function TrackLights() {
  const targets = useMemo(() => Array.from({ length: 4 }, () => new THREE.Object3D()), []);
  const shadow = { castShadow: true, "shadow-mapSize": [2048, 2048], "shadow-bias": -0.0004, "shadow-normalBias": 0.012 } as const;
  return (
    <group>
      <group position={[-0.2, TRACK.y, 0.55]} rotation={[0, -0.42, 0]}>
        <mesh>
          <boxGeometry args={[3.7, 0.022, 0.034]} />
          <meshStandardMaterial color="#dfe1e6" roughness={0.45} metalness={0.3} />
        </mesh>
        {TRACK.heads.map((x, i) => (
          <group key={x} position={[x, -0.03, 0]}>
            <mesh position={[0, -0.012, 0]}>
              <cylinderGeometry args={[0.006, 0.006, 0.03, 12]} />
              <meshStandardMaterial color="#e6e8ec" roughness={0.4} />
            </mesh>
            <group position={[0, -0.05, 0]} rotation={[0.55 + (i % 3) * 0.16, (i % 2 ? 1 : -1) * 0.5, 0]}>
              <mesh rotation={[Math.PI / 2, 0, 0]}>
                <cylinderGeometry args={[0.03, 0.024, 0.1, 28]} />
                <meshStandardMaterial color="#f3f4f6" roughness={0.4} />
              </mesh>
              <mesh position={[0, 0, -0.0505]} rotation={[0, Math.PI, 0]}>
                <circleGeometry args={[0.024, 28]} />
                <meshBasicMaterial color={[9, 8.6, 8]} toneMapped={false} />
              </mesh>
            </group>
          </group>
        ))}
      </group>
      <primitive object={targets[0]} position={[DESK.position[0], DESK_TOP, DESK.position[2]]} />
      <primitive object={targets[1]} position={[-ROOM.halfWidth, 0.9, -0.7]} />
      <primitive object={targets[2]} position={[-0.9, 1.4, ROOM.back]} />
      <primitive object={targets[3]} position={[0.3, 0, 1.4]} />
      <spotLight position={[0.9, TRACK.y - 0.1, 1.1]} target={targets[0]} color="#fff4e6" intensity={46} angle={0.6} penumbra={0.9} decay={2} {...shadow} />
      <spotLight position={[-0.6, TRACK.y - 0.1, 0.4]} target={targets[1]} color="#fff4e6" intensity={40} angle={0.85} penumbra={0.9} decay={2} {...shadow} />
      <spotLight position={[0.4, TRACK.y - 0.1, 0.1]} target={targets[2]} color="#f6f3ff" intensity={36} angle={0.95} penumbra={0.9} decay={2} {...shadow} />
      <spotLight position={[-0.9, TRACK.y - 0.1, 0.9]} target={targets[3]} color="#fff4e6" intensity={30} angle={0.9} penumbra={1} decay={2} />
    </group>
  );
}

/** The set: a blue panelled room with lit joinery, a window on the snow, the desk and what is on it. */
export function Room() {
  const depth = ROOM.front - ROOM.back;
  const floor = useMemo(() => plankFloorSurface([depth / 2.05, (ROOM.halfWidth * 2) / 2.05]), [depth]);
  const veneer = useMemo(() => woodSurface({ hue: 24, light: 44, planks: 1, size: [1024, 512] }), []);
  const cloth = useMemo(() => grainNormal([6, 2], 1.2), []);
  const sparkle = useMemo(() => grainNormal([30, 4], 1.6), []);
  const pile = useMemo(() => grainNormal([70, 70], 3), []);
  const pileTint = useMemo(() => pileTexture([1.6, 1.6]), []);
  const paint = useMemo(() => new THREE.MeshStandardMaterial({ color: BLUE, roughness: 0.46 }), []);

  return (
    <group>
      <Winter sparkle={sparkle} />
      <Shell paint={paint} />
      <Shelving paint={paint} wood={veneer} bays={BAYS} />
      <TrackLights />

      {/* boards run from the window wall towards the camera */}
      <mesh position={[0, 0, (ROOM.front + ROOM.back) / 2]} rotation={[-Math.PI / 2, 0, 0]} receiveShadow>
        <planeGeometry args={[ROOM.halfWidth * 2, depth]} />
        <meshPhysicalMaterial {...floor} normalScale={new THREE.Vector2(0.4, 0.4)} clearcoat={0.25} clearcoatRoughness={0.35} />
      </mesh>
      <BlobRug position={[0.3, 0.001, 0.95]} pile={pile} tint={pileTint} />
      <PlyChair position={[-2.12, 0, -1.3]} turn={1.2} wood={veneer} />
      <MarbleBlock position={[-2.32, 0, -0.55]} />
      <PlyChair position={[-2.1, 0, 0.22]} turn={1.75} wood={veneer} />

      <group position={DESK.position} rotation={[0, DESK.yaw, 0]}>
        <Desk />
        <PlyChair position={[-0.5, 0, -0.82]} turn={0.55} wood={veneer} />
        <Mug />
        <Steam position={[-0.29, DESK_TOP + 0.2, 0.12]} />
        <Books cloth={cloth} />
        <Notepad />
      </group>

      <pointLight position={[WINDOW.x, 1.4, ROOM.back + 0.3]} color="#b9cdf5" intensity={0.5} distance={3} decay={2} />
    </group>
  );
}
