import { useEffect, useRef, type RefObject } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import type * as THREE from "three";

declare global {
  interface Window {
    /** Moves the viewport to (x, y) of the still's frame, in CSS pixels; resolves once that tile is drawn. */
    stillView?: (x: number, y: number) => Promise<void>;
  }
}

const [frameWidth, frameHeight] = new URLSearchParams(window.location.search).get("still")?.split(",").map(Number) ?? [];

/**
 * `?still=width,height` turns the page into one movable tile of a desk view that size, for stills larger than
 * a canvas can hold (tools/still drives it). Animation stands still and the overlay is hidden, so tiles match.
 */
export const STILL = frameWidth > 0 && frameHeight > 0 ? { width: frameWidth, height: frameHeight } : null;

const FRAMES_TO_DRAW = 4;

/** Applies the tile to the camera and to `overlay`, the element holding the DOM laid into the scene. */
export function StillView({ frame, overlay }: { frame: { width: number; height: number }; overlay: RefObject<HTMLElement> }) {
  const { camera, size } = useThree();
  const origin = useRef<[number, number]>([0, 0]);
  const waiting = useRef<{ frames: number; done: () => void } | null>(null);

  useEffect(() => {
    const cam = camera as THREE.PerspectiveCamera & { manual?: boolean };
    const place = (x: number, y: number) => {
      origin.current = [x, y];
      cam.aspect = frame.width / frame.height;
      cam.setViewOffset(frame.width, frame.height, x, y, size.width, size.height);
      // drei lays DOM out for a centred view of the same focal length: slide it from the frame's centre to the tile
      const shiftX = (frame.width - size.width) / 2 - x;
      const shiftY = (frame.height - size.height) / 2 - y;
      if (overlay.current) overlay.current.style.transform = `translate(${shiftX}px, ${shiftY}px)`;
    };
    cam.manual = true;
    place(...origin.current);
    window.stillView = (x, y) =>
      new Promise<void>((done) => {
        place(x, y);
        waiting.current = { frames: FRAMES_TO_DRAW, done };
      });
    return () => {
      delete window.stillView;
      cam.manual = false;
      cam.clearViewOffset();
    };
  }, [camera, size, frame, overlay]);

  useFrame(() => {
    const wait = waiting.current;
    if (!wait || --wait.frames > 0) return;
    waiting.current = null;
    wait.done();
  });

  return null;
}
