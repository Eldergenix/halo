import { forwardRef, useMemo, type MutableRefObject, type ReactNode, type RefObject } from "react";
import { Html, useGLTF } from "@react-three/drei";
import * as THREE from "three";
import { RectAreaLightUniformsLib } from "three/examples/jsm/lights/RectAreaLightUniformsLib.js";

/**
 * "MacBook Neo" by Ranguel, CC BY 4.0,
 * https://sketchfab.com/3d-models/f3dd26684f114b1baffd1b0800876627 (unmodified file, 1024 px textures; placed here).
 * A fan-made model, not an Apple asset.
 */
const MODEL_URL = "/models/macbook_neo.glb";
const MODEL_UNITS_PER_METRE = 1;
const DISPLAY_MATERIAL = "material";
const BODY_MATERIAL = "Anodized_aluminum";
const GLASS_MATERIAL = "Display_glass";
/** The file's pastel body and white keys clip to a glowing blank under the desk spot; a darker albedo keeps the keys and seams readable. */
const ALBEDO_GAIN = 0.5;

/** Size of the DOM laid on the display, in CSS pixels. */
export const SCREEN_PX = { width: 1120, height: 700 } as const;
/** Share of the panel the DOM covers along its tighter side. */
const SCREEN_FILL = 0.995;

RectAreaLightUniformsLib.init();
useGLTF.preload(MODEL_URL);

type Display = { centre: THREE.Vector3; quaternion: THREE.Quaternion; width: number; height: number };

/** Stands the model on the origin facing +z and measures its display panel in the same frame. */
function prepareModel(source: THREE.Object3D): { model: THREE.Object3D; display: Display } {
  const model = source.clone(true);
  model.scale.setScalar(1 / MODEL_UNITS_PER_METRE);

  let panel: THREE.Mesh | null = null;
  model.traverse((node) => {
    const mesh = node as THREE.Mesh;
    if (!mesh.isMesh) return;
    const material = (mesh.material as THREE.MeshStandardMaterial).clone();
    mesh.material = material;
    mesh.castShadow = !material.transparent;
    mesh.receiveShadow = true;
    if (material.name === DISPLAY_MATERIAL) panel = mesh;
    if (material.transparent) mesh.renderOrder = 2;
    // cover glass keeps its reflections but adds no milky diffuse over the picture
    if (material.name === GLASS_MATERIAL) material.color.set("#000000");
    else material.color.multiplyScalar(ALBEDO_GAIN);
    // anodised metal is matte: the file's mirror-smooth value blows out under the screen's own light
    if (material.name === BODY_MATERIAL) material.roughness = Math.max(material.roughness, 0.42);
  });
  if (!panel) throw new Error(`Laptop model has no mesh with the display material "${DISPLAY_MATERIAL}".`);
  const displayMesh: THREE.Mesh = panel;
  // the terminal's DOM is the picture on the display, so the panel itself goes dark
  displayMesh.material = new THREE.MeshBasicMaterial({ color: "#0b0e13", toneMapped: false });

  const measure = (): Display => {
    model.updateMatrixWorld(true);
    const pos = displayMesh.geometry.attributes.position;
    const points = Array.from({ length: pos.count }, (_, i) =>
      new THREE.Vector3().fromBufferAttribute(pos, i).applyMatrix4(displayMesh.matrixWorld),
    );
    const box = new THREE.Box3().setFromPoints(points);
    const band = (box.max.y - box.min.y) * 0.02;
    const mean = (set: THREE.Vector3[]) => set.reduce((a, p) => a.add(p), new THREE.Vector3()).divideScalar(set.length);
    const top = mean(points.filter((p) => p.y > box.max.y - band));
    const bottom = mean(points.filter((p) => p.y < box.min.y + band));
    const up = top.clone().sub(bottom);
    const height = up.length();
    up.normalize();
    const right = new THREE.Vector3(1, 0, 0);
    const normal = new THREE.Vector3().crossVectors(right, up).normalize();
    const centre = top.clone().add(bottom).multiplyScalar(0.5);
    centre.x = (box.min.x + box.max.x) / 2;
    return {
      centre,
      quaternion: new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(right, up, normal)),
      width: box.max.x - box.min.x,
      height,
    };
  };

  // the display stands at the far edge from whoever sits at the keyboard: if it is on the +z side, turn the laptop round
  let display = measure();
  const footprint = new THREE.Box3().setFromObject(model);
  if (display.centre.z > (footprint.min.z + footprint.max.z) / 2) {
    model.rotation.y = Math.PI;
    display = measure();
  }
  const box = new THREE.Box3().setFromObject(model);
  const shift = new THREE.Vector3(-(box.min.x + box.max.x) / 2, -box.min.y, -(box.min.z + box.max.z) / 2);
  model.position.add(shift);
  display.centre.add(shift);
  return { model, display };
}

type LaptopProps = {
  position: [number, number, number];
  scale?: number;
  interactive: boolean;
  onOpen: () => void;
  /** Where the display's DOM is mounted; the canvas's own container when not given. */
  portal?: RefObject<HTMLElement>;
  children: ReactNode;
};

/** The laptop on the desk. The forwarded ref is a plane lying on its display. */
export const Laptop = forwardRef<THREE.Mesh, LaptopProps>(function Laptop(
  { position, scale = 1, interactive, onOpen, portal, children },
  screenRef,
) {
  const { scene } = useGLTF(MODEL_URL);
  const { model, display } = useMemo(() => prepareModel(scene), [scene]);
  const lift = 0.0012;
  const fitWidth = Math.min(display.width, (display.height * SCREEN_PX.width) / SCREEN_PX.height) * SCREEN_FILL;

  return (
    <group position={position} scale={scale}>
      <primitive object={model} />
      <group position={display.centre} quaternion={display.quaternion}>
        <mesh
          ref={screenRef}
          position={[0, 0, lift]}
          onClick={(e) => {
            if (!interactive) return;
            e.stopPropagation();
            onOpen();
          }}
          onPointerOver={() => interactive && (document.body.style.cursor = "pointer")}
          onPointerOut={() => (document.body.style.cursor = "")}
        >
          <planeGeometry args={[display.width, display.height]} />
          <meshBasicMaterial transparent opacity={0} depthWrite={false} />
          <Html
            transform
            distanceFactor={(400 * fitWidth) / SCREEN_PX.width}
            position={[0, 0, lift]}
            zIndexRange={[5, 0]}
            portal={portal as MutableRefObject<HTMLElement> | undefined}
            pointerEvents={interactive ? "none" : "auto"}
          >
            {children}
          </Html>
        </mesh>
        <rectAreaLight
          position={[0, 0, 0.004]}
          rotation={[0, Math.PI, 0]}
          width={display.width}
          height={display.height}
          color="#8fb0e0"
          intensity={0.12}
        />
      </group>
    </group>
  );
});
