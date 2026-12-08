import { Suspense, useCallback, useEffect, useRef, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { Environment, SoftShadows } from "@react-three/drei";
import { Bloom, EffectComposer, N8AO, ToneMapping, Vignette } from "@react-three/postprocessing";
import { ToneMappingMode } from "postprocessing";
import * as THREE from "three";
import { CameraRig } from "./scene/CameraRig";
import { Laptop } from "./scene/Laptop";
import { BLUE, DESK, DESK_TOP, LAPTOP_SCALE, ROOM } from "./scene/layout";
import { Room } from "./scene/Room";
import { STILL, StillView } from "./scene/StillView";
import { Terminal } from "./terminal/Terminal";
import "./app.css";

const EYE = 1.3;

/** `?dpr=4&msaa=0` renders above the screen's own pixel ratio, for stills. */
const QUERY = new URLSearchParams(window.location.search);
const DPR = Number(QUERY.get("dpr")) || null;
const MSAA = QUERY.has("msaa") ? Number(QUERY.get("msaa")) : 8;
/** Bloom and vignette work on the whole picture, so a tiled still leaves them out; `?bloom=0` and `?vignette=0` drop them from a single frame. */
const BLOOM = !STILL && QUERY.get("bloom") !== "0";
const VIGNETTE = !STILL && QUERY.get("vignette") !== "0";

/**
 * Image-based light taken from the room itself: a box of flat cards in the colours of the walls, ceiling and floor,
 * with the shelf lights and ceiling spots as bright cards. It stands in for the light the room bounces around.
 */
function RoomLight() {
  const depth = ROOM.front - ROOM.back;
  const midZ = (ROOM.front + ROOM.back) / 2;
  const width = ROOM.halfWidth * 2;
  const card = (color: THREE.ColorRepresentation, gain: number) => (
    <meshBasicMaterial color={new THREE.Color(color).multiplyScalar(gain)} side={THREE.DoubleSide} toneMapped={false} />
  );
  return (
    <Environment resolution={256} frames={1} environmentIntensity={1}>
      <group position={[0, -EYE, 0]}>
        {[ROOM.back, ROOM.front].map((z) => (
          <mesh key={z} position={[0, ROOM.height / 2, z]}>
            <planeGeometry args={[width, ROOM.height]} />
            {card(BLUE, 0.65)}
          </mesh>
        ))}
        {[-1, 1].map((s) => (
          <mesh key={s} position={[s * ROOM.halfWidth, ROOM.height / 2, midZ]} rotation={[0, Math.PI / 2, 0]}>
            <planeGeometry args={[depth, ROOM.height]} />
            {card(BLUE, 0.65)}
          </mesh>
        ))}
        <mesh position={[0, ROOM.height, midZ]} rotation={[Math.PI / 2, 0, 0]}>
          <planeGeometry args={[width, depth]} />
          {card("#c6cff2", 0.7)}
        </mesh>
        <mesh position={[0, 0, midZ]} rotation={[Math.PI / 2, 0, 0]}>
          <planeGeometry args={[width, depth]} />
          {card("#8a6248", 0.4)}
        </mesh>
        {[1.3, 1.74, 2.16].map((y) => (
          <mesh key={y} position={[-0.6, y, ROOM.back + 0.1]}>
            <planeGeometry args={[4, 0.035]} />
            {card("#dfe8ff", 14)}
          </mesh>
        ))}
        {[-1.4, -0.5, 0.4, 1.3].map((x) => (
          <mesh key={x} position={[x, ROOM.height - 0.02, 0.6 - x * 0.4]} rotation={[Math.PI / 2, 0, 0]}>
            <circleGeometry args={[0.07, 24]} />
            {card("#fff4e6", 60)}
          </mesh>
        ))}
      </group>
    </Environment>
  );
}

/** Attribution the CC BY 4.0 models require, shown on the page itself. */
function Credits({ onClose }: { onClose: () => void }) {
  return (
    <aside className="credits" aria-label="Credits">
      <p>
        Laptop: <a href="https://sketchfab.com/3d-models/f3dd26684f114b1baffd1b0800876627" target="_blank" rel="noopener">"MacBook Neo"</a> by
        Ranguel, a fan-made model, not an Apple asset. Desk:{" "}
        <a href="https://sketchfab.com/3d-models/05de9f03e78449ad8691715f02b74839" target="_blank" rel="noopener">"Sci-Fi Table"</a> by nenkea.
        Both under <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener">CC BY 4.0</a>, resized, recoloured and lit
        for this scene.
      </p>
      <p>The room, textures and shaders are built in code for SignOff. Fonts: JetBrains Mono and Inter (SIL OFL 1.1).</p>
      <button type="button" onClick={onClose}>
        Close
      </button>
    </aside>
  );
}

export default function App() {
  const [zoomed, setZoomed] = useState(false);
  const [credits, setCredits] = useState(false);
  const screen = useRef<THREE.Mesh>(null);
  const stillOverlay = useRef<HTMLDivElement>(null);
  const open = useCallback(() => setZoomed(true), []);
  const close = useCallback(() => setZoomed(false), []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") close();
      else if (!zoomed && (e.key === "Enter" || e.key === " ")) open();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [zoomed, open, close]);

  return (
    <main className={zoomed ? "stage zoomed" : STILL ? "stage still" : "stage"}>
      <Canvas
        shadows
        dpr={DPR ?? [1, 2]}
        camera={{ fov: 52, near: 0.02, far: 60 }}
        gl={{ antialias: false, powerPreference: "high-performance" }}
      >
        <SoftShadows size={22} samples={16} focus={0.7} />
        <color attach="background" args={["#060a1c"]} />
        <Suspense fallback={null}>
          <Room />
          <group position={DESK.position} rotation={[0, DESK.yaw, 0]}>
            <Laptop ref={screen} position={[0, DESK_TOP, 0.04]} scale={LAPTOP_SCALE} interactive={!zoomed} onOpen={open} portal={STILL ? stillOverlay : undefined}>
              <Terminal active={zoomed} onExit={close} />
            </Laptop>
          </group>
          <RoomLight />
          <EffectComposer multisampling={MSAA}>
            <N8AO aoRadius={0.3} distanceFalloff={0.8} intensity={2.6} quality="high" color="#04081f" />
            {BLOOM ? <Bloom mipmapBlur luminanceThreshold={1.1} luminanceSmoothing={0.25} intensity={0.3} /> : <></>}
            <ToneMapping mode={ToneMappingMode.NEUTRAL} />
            {VIGNETTE ? <Vignette eskil={false} offset={0.2} darkness={0.42} /> : <></>}
          </EffectComposer>
        </Suspense>
        <CameraRig zoomed={zoomed} screen={screen} />
        {STILL && <StillView frame={STILL} overlay={stillOverlay} />}
      </Canvas>
      {STILL && <div ref={stillOverlay} className="still-overlay" />}

      <header className="hud top">
        <span className="brand">SIGNOFF</span>
        <nav>
          <a href="https://huggingface.co/eldergenix/SignOff-Muse-Glimmer-30B" target="_blank" rel="noopener">
            Model
          </a>
          <a href="https://huggingface.co/datasets/eldergenix/signoff-data" target="_blank" rel="noopener">
            Data
          </a>
          <button type="button" className="link" aria-expanded={credits} onClick={() => setCredits((v) => !v)}>
            Credits
          </button>
        </nav>
      </header>
      {credits && <Credits onClose={() => setCredits(false)} />}
      <footer className="hud bottom">
        {zoomed ? (
          <button type="button" onClick={close}>
            Back to the desk · Esc
          </button>
        ) : (
          <button type="button" onClick={open}>
            Click the laptop to talk to the agent
          </button>
        )}
      </footer>
    </main>
  );
}
