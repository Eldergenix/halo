import { useMemo } from "react";
import { useGLTF } from "@react-three/drei";
import * as THREE from "three";
import { DESK, DESK_TOP } from "./layout";

/**
 * "Sci-Fi Table" by nenkea, CC BY 4.0,
 * https://sketchfab.com/3d-models/05de9f03e78449ad8691715f02b74839 (unmodified file; resized to the room and lit here).
 */
const MODEL_URL = "/models/sci_fi_table.glb";
const LIGHT_MATERIAL = "Table_Light";
const INSET_MATERIAL = "Table_Plate_Black";

useGLTF.preload(MODEL_URL);

/** The desk, resized to DESK's footprint with its top at DESK_TOP, standing on the floor at the origin. */
export function Desk() {
  const { scene } = useGLTF(MODEL_URL);
  const model = useMemo(() => {
    const table = scene.clone(true);
    const size = new THREE.Box3().setFromObject(table).getSize(new THREE.Vector3());
    table.scale.set(DESK.width / size.x, DESK_TOP / size.y, DESK.depth / size.z);
    const box = new THREE.Box3().setFromObject(table);
    table.position.set(-(box.min.x + box.max.x) / 2, -box.min.y, -(box.min.z + box.max.z) / 2);
    table.traverse((node) => {
      const mesh = node as THREE.Mesh;
      if (!mesh.isMesh) return;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      const material = (mesh.material as THREE.MeshStandardMaterial).clone();
      if (material.name === LIGHT_MATERIAL) {
        material.emissive.set("#bcd2ff");
        material.emissiveIntensity = 3.2;
        mesh.castShadow = false;
      }
      if (material.name === INSET_MATERIAL) {
        // the inset lies in the plane of the top it is set into
        material.polygonOffset = true;
        material.polygonOffsetFactor = -2;
        material.polygonOffsetUnits = -2;
        material.roughness = 0.22;
      }
      mesh.material = material;
    });
    return table;
  }, [scene]);
  return <primitive object={model} />;
}
