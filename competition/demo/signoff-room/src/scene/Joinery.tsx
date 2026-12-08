import { useMemo } from "react";
import * as THREE from "three";

type Vec3 = [number, number, number];

function ringGeometry(w: number, h: number, strip: number, depth: number) {
  const shape = new THREE.Shape();
  shape.moveTo(-w / 2, -h / 2);
  shape.lineTo(w / 2, -h / 2);
  shape.lineTo(w / 2, h / 2);
  shape.lineTo(-w / 2, h / 2);
  shape.closePath();
  const hole = new THREE.Path();
  hole.moveTo(-w / 2 + strip, -h / 2 + strip);
  hole.lineTo(-w / 2 + strip, h / 2 - strip);
  hole.lineTo(w / 2 - strip, h / 2 - strip);
  hole.lineTo(w / 2 - strip, -h / 2 + strip);
  hole.closePath();
  shape.holes.push(hole);
  const round = Math.min(strip * 0.32, depth * 0.8);
  return new THREE.ExtrudeGeometry(shape, {
    depth: depth - round,
    bevelEnabled: true,
    bevelSize: round,
    bevelOffset: -round,
    bevelThickness: round,
    bevelSegments: 4,
  });
}

/**
 * A panel moulding in the XY plane, centred on the origin and standing proud towards +z:
 * a bold outer frame with rounded shoulders and a fine bead inside it.
 */
export function Moulding({ w, h, material, strip = 0.04 }: { w: number; h: number; material: THREE.Material; strip?: number }) {
  const [outer, bead] = useMemo(
    () => [ringGeometry(w, h, strip, 0.016), ringGeometry(w - strip * 2.7, h - strip * 2.7, strip * 0.36, 0.008)],
    [w, h, strip],
  );
  return (
    <group>
      <mesh geometry={outer} material={material} castShadow receiveShadow />
      <mesh geometry={bead} material={material} receiveShadow />
    </group>
  );
}

/** A round bar from a to b. */
export function Rod({ a, b, radius, material }: { a: Vec3; b: Vec3; radius: number; material: THREE.Material }) {
  const from = new THREE.Vector3(...a);
  const to = new THREE.Vector3(...b);
  const dir = to.clone().sub(from);
  return (
    <mesh
      position={from.clone().add(to).multiplyScalar(0.5)}
      quaternion={new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.clone().normalize())}
      material={material}
      castShadow
    >
      <cylinderGeometry args={[radius, radius, dir.length(), 20]} />
    </mesh>
  );
}
