/** Shared measurements of the set, in metres. */
export const DESK_TOP = 0.75;

/** The desk's footprint, where it stands on the floor, and how far it is turned towards the camera. */
export const DESK = { width: 1.9, depth: 0.82, position: [0.55, 0, 0.7] as [number, number, number], yaw: 0.38 } as const;

/** The laptop is shown at the size of a 16-inch machine. */
export const LAPTOP_SCALE = 1.2;

/** The room is open towards the camera; `back` is the z of the wall behind the desk. */
export const ROOM = { halfWidth: 2.7, back: -2.3, front: 3.4, height: 2.7 } as const;

/** The tall window in the back wall. */
export const WINDOW = { x: 1.12, width: 0.84, bottom: 0.32, top: 2.2 } as const;

export const BLUE = "#1233d6";
