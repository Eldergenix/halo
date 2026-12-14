import { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { STILL } from "./StillView";
import { ROOM, WINDOW } from "./layout";
import { cityTexture } from "./textures";

const WALL_Z = ROOM.back;

export const PLAIN_VERTEX = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

export const NOISE_GLSL = /* glsl */ `
  float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
  }
  float fbm(vec2 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 5; i++) { v += a * noise(p); p *= 2.03; a *= 0.5; }
    return v;
  }
`;

// Frost creeps in from the edges of each pane; the middle stays clear with a faint haze.
const FROST_FRAGMENT = /* glsl */ `
  varying vec2 vUv;
  uniform vec2 uSize;
  uniform float uBarY;
  ${NOISE_GLSL}
  void main() {
    vec2 p = vUv * uSize;
    float edgeX = min(min(p.x, uSize.x - p.x), abs(p.x - uSize.x * 0.5));
    float barY = uBarY * uSize.y;
    float edgeY = min(min(p.y, uSize.y - p.y), abs(p.y - barY));
    float rough = fbm(p * 9.0) * 0.16 + fbm(p * 34.0) * 0.05;
    float sides = 1.0 - smoothstep(0.0, 0.05, edgeX - rough * 0.3);
    float sill = 1.0 - smoothstep(0.0, 0.07, min(p.y - 0.05, abs(p.y - barY) + 0.05) - rough * 0.4);
    float top = 1.0 - smoothstep(0.0, 0.05, edgeY - rough * 0.4);
    float frost = clamp(max(max(sides, top * 0.8), sill), 0.0, 1.0);
    // rime: a fine grain that thins out away from the edges, with the odd bright crystal
    float grain = fbm(p * 70.0) * 0.6 + hash(floor(p * 900.0)) * 0.4;
    float crystal = step(0.985, hash(floor(p * 520.0)));
    float haze = 0.015 + fbm(p * 3.0) * 0.02;
    vec3 colour = mix(vec3(0.74, 0.82, 0.94), vec3(1.0), crystal * 0.8 + grain * 0.25);
    gl_FragColor = vec4(colour, clamp(frost * (0.45 + grain * 0.5) + haze, 0.0, 0.92));
  }
`;

function WindowGlass() {
  const height = WINDOW.top - WINDOW.bottom;
  const uniforms = useMemo(
    () => ({ uSize: { value: new THREE.Vector2(WINDOW.width, height) }, uBarY: { value: 0.7 } }),
    [height],
  );
  return (
    <mesh position={[WINDOW.x, WINDOW.bottom + height / 2, WALL_Z - 0.03]}>
      <planeGeometry args={[WINDOW.width, height]} />
      <shaderMaterial uniforms={uniforms} vertexShader={PLAIN_VERTEX} fragmentShader={FROST_FRAGMENT} transparent depthWrite={false} />
    </mesh>
  );
}

/** How far beyond the wall the far side of the street stands. */
const CITY_DISTANCE = 6;
const SNOW_BOX = { width: 6, height: 5.5, near: WALL_Z - 0.3, far: WALL_Z - CITY_DISTANCE + 0.3 } as const;

const SNOW_VERTEX = /* glsl */ `
  attribute vec4 aSeed;
  uniform float uTime;
  uniform float uScale;
  uniform vec3 uBox;
  varying float vFade;
  void main() {
    vec3 p = position;
    float fall = 0.22 + aSeed.x * 0.3;
    p.y = mod(p.y - uTime * fall, uBox.y);
    p.x += sin(uTime * (0.3 + aSeed.y * 0.5) + aSeed.z * 6.28) * (0.08 + aSeed.w * 0.16) + uTime * 0.05;
    p.x = mod(p.x + uBox.x * 0.5, uBox.x) - uBox.x * 0.5;
    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    gl_Position = projectionMatrix * mv;
    // mostly fine flakes, a few fat ones that read as soft discs close to the glass
    float big = pow(aSeed.w, 4.0);
    gl_PointSize = max(1.5, (0.006 + big * 0.03) * uScale / -mv.z);
    vFade = smoothstep(0.0, 0.4, p.y) * (0.5 + aSeed.y * 0.5) * (1.0 - big * 0.55);
  }
`;

const SNOW_FRAGMENT = /* glsl */ `
  varying float vFade;
  void main() {
    float d = length(gl_PointCoord - 0.5);
    float a = (1.0 - smoothstep(0.12, 0.5, d)) * vFade;
    gl_FragColor = vec4(vec3(1.6, 1.68, 1.85), a);
  }
`;

function Snowfall({ count = 7000 }: { count?: number }) {
  const material = useRef<THREE.ShaderMaterial>(null);
  const geometry = useMemo(() => {
    const pos = new Float32Array(count * 3);
    const seed = new Float32Array(count * 4);
    let a = 4242;
    const r = () => ((a = (a * 1664525 + 1013904223) >>> 0) / 4294967296);
    for (let i = 0; i < count; i++) {
      pos[i * 3] = (r() - 0.5) * SNOW_BOX.width;
      pos[i * 3 + 1] = r() * SNOW_BOX.height;
      pos[i * 3 + 2] = SNOW_BOX.near + Math.pow(r(), 1.4) * (SNOW_BOX.far - SNOW_BOX.near);
      for (let k = 0; k < 4; k++) seed[i * 4 + k] = r();
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("aSeed", new THREE.BufferAttribute(seed, 4));
    return geo;
  }, [count]);
  const uniforms = useMemo(
    () => ({ uTime: { value: 0 }, uScale: { value: 1 }, uBox: { value: new THREE.Vector3(SNOW_BOX.width, SNOW_BOX.height, 0) } }),
    [],
  );
  useFrame(({ gl, camera }, dt) => {
    const m = material.current;
    if (!m) return;
    if (!STILL) m.uniforms.uTime.value += dt;
    // pixels per metre at one metre, read off the projection so a tile of a larger frame keeps the frame's flake size
    m.uniforms.uScale.value = (camera.projectionMatrix.elements[5] * gl.domElement.height) / 2;
  });
  return (
    <points geometry={geometry} frustumCulled={false} position={[WINDOW.x, 0.2, 0]}>
      <shaderMaterial ref={material} uniforms={uniforms} vertexShader={SNOW_VERTEX} fragmentShader={SNOW_FRAGMENT} transparent depthWrite={false} toneMapped={false} />
    </points>
  );
}

/** Snow banked on a ledge outside the glass: the sill, or a glazing bar. */
function LedgeSnow({ sparkle, y, depth, height }: { sparkle: THREE.Texture; y: number; depth: number; height: number }) {
  const geometry = useMemo(() => {
    const geo = new THREE.PlaneGeometry(WINDOW.width, depth, 160, 12);
    geo.rotateX(-Math.PI / 2);
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const z = pos.getZ(i);
      const drift = Math.sin(x * 5.1 + y) * 0.22 + Math.sin(x * 13.7 + 1.0 + y * 3.0) * 0.14 + Math.sin(x * 41.0) * 0.05;
      pos.setY(i, height * (1 + drift) * Math.cos((z / depth) * Math.PI));
    }
    geo.computeVertexNormals();
    return geo;
  }, [y, depth, height]);
  return (
    <mesh geometry={geometry} position={[WINDOW.x, y, WALL_Z - 0.05 - depth / 2]}>
      <meshStandardMaterial color="#eef2fa" roughness={0.85} normalMap={sparkle} emissive="#3a4a6c" emissiveIntensity={0.3} />
    </mesh>
  );
}

/** Everything beyond the glass: the skyline, falling snow, the banked ledge and the frosted panes. */
export function Winter({ sparkle }: { sparkle: THREE.Texture }) {
  const city = useMemo(cityTexture, []);
  return (
    <group>
      <mesh position={[WINDOW.x, 1.5, WALL_Z - CITY_DISTANCE]}>
        <planeGeometry args={[10, 10]} />
        <meshBasicMaterial map={city} toneMapped={false} color="#d8d8d8" />
      </mesh>
      <Snowfall />
      <LedgeSnow sparkle={sparkle} y={WINDOW.bottom + 0.035} depth={0.22} height={0.075} />
      <LedgeSnow sparkle={sparkle} y={WINDOW.bottom + (WINDOW.top - WINDOW.bottom) * 0.7 + 0.02} depth={0.05} height={0.022} />
      <WindowGlass />
    </group>
  );
}
