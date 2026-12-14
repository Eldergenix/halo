import { useMemo } from "react";
import * as THREE from "three";
import { Rod } from "./Joinery";
import { marbleTexture, type SurfaceMaps } from "./textures";

type Vec3 = [number, number, number];

/** A thin moulded panel: dished across its width, rolled along its depth, with a rounded outline. */
function mouldedPanel(width: number, depth: number, dish: number, roll: number) {
  const geo = new THREE.BoxGeometry(width, 0.012, depth, 32, 2, 32);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const u = (pos.getX(i) / width) * 2;
    const v = (pos.getZ(i) / depth) * 2;
    pos.setX(i, pos.getX(i) * (1 - 0.3 * Math.abs(v) ** 3));
    pos.setZ(i, pos.getZ(i) * (1 - 0.12 * Math.abs(u) ** 3));
    pos.setY(i, pos.getY(i) + dish * u * u + roll * v * Math.abs(v));
  }
  geo.computeVertexNormals();
  return geo;
}

/** A side chair in moulded plywood on a bent steel frame. */
export function PlyChair({ position, turn, wood }: { position: Vec3; turn: number; wood: SurfaceMaps }) {
  const seat = useMemo(() => mouldedPanel(0.5, 0.46, 0.03, -0.022), []);
  const back = useMemo(() => mouldedPanel(0.46, 0.3, 0.045, 0.012), []);
  const steel = useMemo(() => new THREE.MeshStandardMaterial({ color: "#d5d8de", metalness: 1, roughness: 0.16 }), []);
  const ply = (
    <meshPhysicalMaterial {...wood} color="#ffffff" clearcoat={0.5} clearcoatRoughness={0.25} normalScale={new THREE.Vector2(0.4, 0.4)} />
  );
  return (
    <group position={position} rotation={[0, turn, 0]}>
      <mesh geometry={seat} position={[0, 0.44, 0.02]} rotation={[0.06, 0, 0]} castShadow receiveShadow>
        {ply}
      </mesh>
      <mesh geometry={back} position={[0, 0.73, -0.23]} rotation={[Math.PI / 2 - 0.22, 0, 0]} castShadow receiveShadow>
        {ply}
      </mesh>
      <Rod a={[0, 0.425, -0.08]} b={[0, 0.72, -0.25]} radius={0.011} material={steel} />
      <Rod a={[-0.17, 0.42, 0.14]} b={[0.17, 0.42, 0.14]} radius={0.008} material={steel} />
      <Rod a={[-0.14, 0.42, -0.1]} b={[0.14, 0.42, -0.1]} radius={0.008} material={steel} />
      <Rod a={[0, 0.42, 0.14]} b={[0, 0.42, -0.1]} radius={0.01} material={steel} />
      {[-1, 1].map((s) => (
        <group key={s}>
          <Rod a={[s * 0.17, 0.42, 0.14]} b={[s * 0.23, 0, 0.21]} radius={0.008} material={steel} />
          <Rod a={[s * 0.14, 0.42, -0.1]} b={[s * 0.2, 0, -0.2]} radius={0.008} material={steel} />
        </group>
      ))}
    </group>
  );
}

export function MarbleBlock({ position }: { position: Vec3 }) {
  const marble = useMemo(marbleTexture, []);
  return (
    <mesh position={[position[0], position[1] + 0.26, position[2]]} castShadow receiveShadow>
      <boxGeometry args={[0.42, 0.52, 0.42]} />
      <meshPhysicalMaterial map={marble} roughness={0.25} clearcoat={0.6} clearcoatRoughness={0.2} />
    </mesh>
  );
}

/** A deep-pile rug cut to a soft, lobed outline. */
export function BlobRug({ position, pile, tint }: { position: Vec3; pile: THREE.Texture; tint: THREE.Texture }) {
  const geometry = useMemo(() => {
    const outline: [number, number][] = [
      [-1.75, 0.1], [-1.5, 0.85], [-0.7, 1.1], [-0.15, 0.7], [0.5, 0.95], [1.35, 1.15], [1.85, 0.4],
      [1.6, -0.45], [0.95, -0.75], [0.6, -1.3], [-0.3, -1.45], [-0.85, -0.85], [-1.45, -0.7],
    ];
    const curve = new THREE.CatmullRomCurve3(outline.map(([x, y]) => new THREE.Vector3(x, y, 0)), true, "catmullrom", 0.6);
    const shape = new THREE.Shape(curve.getPoints(160).map((p) => new THREE.Vector2(p.x, p.y)));
    const geo = new THREE.ExtrudeGeometry(shape, { depth: 0.014, bevelEnabled: true, bevelSize: 0.012, bevelThickness: 0.01, bevelSegments: 4 });
    geo.rotateX(-Math.PI / 2);
    return geo;
  }, []);
  return (
    <mesh geometry={geometry} position={position} scale={[1.22, 1, 1.22]} receiveShadow>
      <meshPhysicalMaterial color="#1130ea" map={tint} roughness={1} sheen={0.35} sheenRoughness={0.6} sheenColor="#4f6cff" normalMap={pile} normalScale={new THREE.Vector2(1.4, 1.4)} />
    </mesh>
  );
}
