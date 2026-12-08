import { useEffect, useMemo, type RefObject } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";
import { STILL } from "./StillView";

const DESK_POSE = {
  position: new THREE.Vector3(1.55, 1.62, 3.05),
  target: new THREE.Vector3(-0.6, 0.86, -1.0),
};
const SETTLE_SECONDS = 0.38;

/**
 * Moves the camera between the desk view and a head-on view of the display.
 * At the display the pose is exact, so the terminal's DOM sits square in the viewport.
 */
export function CameraRig({ zoomed, screen }: { zoomed: boolean; screen: RefObject<THREE.Mesh> }) {
  const { camera, size, pointer } = useThree();
  const state = useMemo(
    () => ({
      target: DESK_POSE.target.clone(),
      goalPos: new THREE.Vector3(),
      goalTarget: new THREE.Vector3(),
      normal: new THREE.Vector3(),
      scale: new THREE.Vector3(),
    }),
    [],
  );

  useEffect(() => {
    camera.position.copy(DESK_POSE.position);
    camera.lookAt(DESK_POSE.target);
  }, [camera]);

  useFrame((_, dt) => {
    const cam = camera as THREE.PerspectiveCamera;
    const mesh = screen.current;
    if (zoomed && mesh) {
      mesh.getWorldPosition(state.goalTarget);
      mesh.getWorldDirection(state.normal);
      const half = Math.tan(THREE.MathUtils.degToRad(cam.fov / 2));
      const panel = (mesh.geometry as THREE.PlaneGeometry).parameters;
      const scale = mesh.getWorldScale(state.scale).x;
      const fitHeight = (panel.height * scale) / 2 / half;
      const fitWidth = (panel.width * scale) / 2 / (half * cam.aspect);
      const distance = Math.max(fitHeight, fitWidth) * 1.17;
      state.goalPos.copy(state.goalTarget).addScaledVector(state.normal, distance);
    } else {
      const narrow = size.width / size.height < 1;
      state.goalPos.copy(DESK_POSE.position);
      if (!STILL) {
        state.goalPos.x += pointer.x * 0.06;
        state.goalPos.y += pointer.y * 0.03;
      }
      if (narrow) state.goalPos.z += 0.25;
      state.goalTarget.copy(DESK_POSE.target);
    }
    const k = 1 - Math.exp(-dt / (SETTLE_SECONDS / 3));
    cam.position.lerp(state.goalPos, k);
    state.target.lerp(state.goalTarget, k);
    cam.lookAt(state.target);
  });

  return null;
}
