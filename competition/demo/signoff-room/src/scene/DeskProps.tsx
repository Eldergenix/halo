import { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { STILL } from "./StillView";
import { DESK_TOP } from "./layout";
import { pagesTexture, paperTexture, spineTexture } from "./textures";
import { NOISE_GLSL, PLAIN_VERTEX } from "./Winter";

const STEAM_FRAGMENT = /* glsl */ `
  varying vec2 vUv;
  uniform float uTime;
  ${NOISE_GLSL}
  void main() {
    vec2 p = vUv;
    p.x += (fbm(vec2(p.y * 3.0 - uTime * 0.25, uTime * 0.1)) - 0.5) * 0.5 * p.y;
    float column = 1.0 - smoothstep(0.0, 0.34, abs(p.x - 0.5));
    float wisps = fbm(vec2(p.x * 5.0, p.y * 4.0 - uTime * 0.45));
    float fade = smoothstep(0.0, 0.12, vUv.y) * (1.0 - smoothstep(0.35, 1.0, vUv.y));
    gl_FragColor = vec4(vec3(1.0, 0.95, 0.88), column * wisps * wisps * fade * 0.3);
  }
`;

export function Steam({ position }: { position: [number, number, number] }) {
  const material = useRef<THREE.ShaderMaterial>(null);
  const uniforms = useMemo(() => ({ uTime: { value: 0 } }), []);
  useFrame((_, dt) => {
    if (material.current && !STILL) material.current.uniforms.uTime.value += dt;
  });
  return (
    <mesh position={position}>
      <planeGeometry args={[0.1, 0.22]} />
      <shaderMaterial ref={material} uniforms={uniforms} vertexShader={PLAIN_VERTEX} fragmentShader={STEAM_FRAGMENT} transparent depthWrite={false} />
    </mesh>
  );
}

export function Mug() {
  const body = useMemo(() => {
    const pts = [
      [0, 0.004],
      [0.031, 0.004],
      [0.034, 0],
      [0.037, 0.002],
      [0.04, 0.012],
      [0.0415, 0.09],
      [0.041, 0.097],
      [0.039, 0.098],
      [0.0375, 0.094],
      [0.0365, 0.016],
      [0.033, 0.01],
      [0, 0.01],
    ].map(([r, y]) => new THREE.Vector2(r, y));
    return new THREE.LatheGeometry(pts, 72);
  }, []);
  const handle = useMemo(() => {
    const curve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0.039, 0.078, 0),
      new THREE.Vector3(0.06, 0.08, 0),
      new THREE.Vector3(0.07, 0.056, 0),
      new THREE.Vector3(0.06, 0.03, 0),
      new THREE.Vector3(0.039, 0.024, 0),
    ]);
    return new THREE.TubeGeometry(curve, 40, 0.0055, 14);
  }, []);
  const glaze = { color: "#ece7dc", roughness: 0.22, clearcoat: 1, clearcoatRoughness: 0.08 } as const;
  return (
    <group position={[-0.29, DESK_TOP, 0.12]} rotation={[0, -2.3, 0]}>
      <mesh geometry={body} castShadow receiveShadow>
        <meshPhysicalMaterial {...glaze} side={THREE.DoubleSide} />
      </mesh>
      <mesh geometry={handle} castShadow>
        <meshPhysicalMaterial {...glaze} />
      </mesh>
      <mesh position={[0, 0.084, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[0.0372, 48]} />
        <meshPhysicalMaterial color="#1a0d07" roughness={0.05} clearcoat={1} />
      </mesh>
      {/* cork coaster */}
      <mesh position={[0, -0.0005, 0]} receiveShadow>
        <cylinderGeometry args={[0.052, 0.052, 0.004, 48]} />
        <meshStandardMaterial color="#8a6a48" roughness={0.95} />
      </mesh>
    </group>
  );
}

const BOOKS = [
  { label: "PREPARE", color: "#253f5f", ink: "#e9dcb8", w: 0.25, h: 0.034, turn: 0.05 },
  { label: "SIMULATE", color: "#b39b6e", ink: "#2b2118", w: 0.235, h: 0.028, turn: -0.07 },
  { label: "ASK", color: "#6f2823", ink: "#e9dcb8", w: 0.245, h: 0.04, turn: 0.03 },
  { label: "EXECUTE", color: "#2a4034", ink: "#e9dcb8", w: 0.22, h: 0.03, turn: -0.11 },
] as const;

export function Books({ cloth }: { cloth: THREE.Texture }) {
  const spines = useMemo(() => BOOKS.map((b) => spineTexture(b.label, b.color, b.ink)), []);
  const pages = useMemo(pagesTexture, []);
  const depth = 0.17;
  let y = 0;
  return (
    <group position={[0.5, DESK_TOP, -0.06]} rotation={[0, -0.28, 0]}>
      {BOOKS.map((b, i) => {
        const centre = y + b.h / 2;
        y += b.h;
        const cover = 0.003;
        return (
          <group key={b.label} position={[0, centre, 0]} rotation={[0, b.turn, 0]}>
            {[-1, 1].map((s) => (
              <mesh key={s} position={[0, (s * (b.h - cover)) / 2, 0]} castShadow receiveShadow>
                <boxGeometry args={[b.w, cover, depth]} />
                <meshStandardMaterial color={b.color} roughness={0.85} normalMap={cloth} />
              </mesh>
            ))}
            <mesh position={[0.004, 0, -0.003]} castShadow>
              <boxGeometry args={[b.w - 0.012, b.h - cover * 2, depth - 0.012]} />
              <meshStandardMaterial map={pages} roughness={0.95} />
            </mesh>
            <mesh position={[0, 0, depth / 2 - 0.0015]} castShadow>
              <boxGeometry args={[b.w, b.h, 0.003]} />
              <meshStandardMaterial map={spines[i]} roughness={0.85} normalMap={cloth} />
            </mesh>
          </group>
        );
      })}
    </group>
  );
}

export function Plant({ position, scale = 1 }: { position: [number, number, number]; scale?: number }) {
  const leaf = useMemo(() => {
    const geo = new THREE.PlaneGeometry(1, 1, 10, 24);
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const u = pos.getX(i) * 2;
      const t = pos.getY(i) + 0.5;
      const w = Math.pow(Math.sin(Math.PI * Math.pow(t, 0.8)), 0.75) * 0.3;
      pos.setX(i, u * w);
      pos.setY(i, t);
      pos.setZ(i, Math.abs(u) * w * 0.35 - t * t * 0.3 + Math.sin(t * 16) * Math.abs(u) * 0.006);
    }
    geo.computeVertexNormals();
    return geo;
  }, []);
  const leaves = useMemo(() => {
    const r = [0.13, 0.71, 0.42, 0.93, 0.28, 0.6, 0.05, 0.84, 0.37, 0.51, 0.19, 0.77, 0.66];
    return r.map((v, i) => ({
      yaw: (i / r.length) * Math.PI * 2 + v,
      tilt: 0.25 + v * 0.75,
      size: 0.16 + r[(i * 5) % r.length] * 0.12,
      stem: 0.1 + r[(i * 3) % r.length] * 0.2,
      shade: r[(i * 7) % r.length],
    }));
  }, []);
  return (
    <group position={position} scale={scale}>
      <mesh position={[0, 0.08, 0]} castShadow receiveShadow>
        <cylinderGeometry args={[0.1, 0.072, 0.16, 48]} />
        <meshStandardMaterial color="#a65a3e" roughness={0.9} />
      </mesh>
      <mesh position={[0, 0.162, 0]} rotation={[Math.PI / 2, 0, 0]} castShadow>
        <torusGeometry args={[0.1, 0.011, 12, 48]} />
        <meshStandardMaterial color="#a65a3e" roughness={0.9} />
      </mesh>
      <mesh position={[0, 0.15, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[0.095, 32]} />
        <meshStandardMaterial color="#1c140e" roughness={1} />
      </mesh>
      {leaves.map((l, i) => (
        <group key={i} position={[0, 0.15, 0]} rotation={[0, l.yaw, 0]}>
          <group rotation={[l.tilt, 0, 0]}>
            <mesh position={[0, l.stem / 2, 0]} castShadow>
              <cylinderGeometry args={[0.003, 0.004, l.stem, 8]} />
              <meshStandardMaterial color="#3d5a34" roughness={0.7} />
            </mesh>
            <mesh geometry={leaf} position={[0, l.stem, 0]} scale={l.size} castShadow receiveShadow>
              <meshPhysicalMaterial
                color={new THREE.Color().setHSL(0.32 + l.shade * 0.03, 0.62, 0.12 + l.shade * 0.07)}
                roughness={0.38}
                clearcoat={0.5}
                clearcoatRoughness={0.3}
                side={THREE.DoubleSide}
              />
            </mesh>
          </group>
        </group>
      ))}
    </group>
  );
}

export function Notepad() {
  const paper = useMemo(paperTexture, []);
  return (
    <group position={[0.34, DESK_TOP, 0.2]} rotation={[0, -0.2, 0]}>
      <mesh position={[0, 0.006, 0]} castShadow receiveShadow>
        <boxGeometry args={[0.148, 0.012, 0.21]} />
        <meshStandardMaterial color="#ece4cf" roughness={0.95} />
      </mesh>
      <mesh position={[0, 0.0122, 0]} rotation={[-Math.PI / 2, 0, 0]} receiveShadow>
        <planeGeometry args={[0.148, 0.21]} />
        <meshStandardMaterial map={paper} roughness={0.92} />
      </mesh>
      <mesh position={[0, 0.0135, -0.098]} castShadow>
        <boxGeometry args={[0.148, 0.004, 0.014]} />
        <meshStandardMaterial color="#3a2a22" roughness={0.7} />
      </mesh>
      {/* pencil: hexagonal barrel, ferrule, eraser, sharpened tip */}
      <group position={[0.105, 0.0045, 0.015]} rotation={[0, 0.45, Math.PI / 2]}>
        <mesh castShadow>
          <cylinderGeometry args={[0.0038, 0.0038, 0.15, 6]} />
          <meshPhysicalMaterial color="#d6a429" roughness={0.35} clearcoat={0.8} />
        </mesh>
        <mesh position={[0, 0.079, 0]}>
          <cylinderGeometry args={[0.004, 0.004, 0.009, 12]} />
          <meshStandardMaterial color="#b9b9b9" metalness={1} roughness={0.3} />
        </mesh>
        <mesh position={[0, 0.088, 0]}>
          <cylinderGeometry args={[0.0036, 0.0036, 0.009, 12]} />
          <meshStandardMaterial color="#c9706a" roughness={0.9} />
        </mesh>
        <mesh position={[0, -0.083, 0]} rotation={[Math.PI, 0, 0]}>
          <coneGeometry args={[0.0038, 0.016, 6]} />
          <meshStandardMaterial color="#d9b98a" roughness={0.8} />
        </mesh>
      </group>
    </group>
  );
}
