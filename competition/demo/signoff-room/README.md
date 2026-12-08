# SignOff room

A blue panelled room in three.js with a desk in it. Click the laptop and the camera moves into its screen, where a terminal talks to the SignOff agent.

Stack: Vite, React 18, TypeScript, three.js through @react-three/fiber and drei. This is the stack Lovable projects use.

```
npm install
npm run dev
```

## Large stills

A still bigger than one canvas is rendered as overlapping tiles and stitched. With the built site served (`npm run build && npx vite preview --port 4173`), and Playwright, Pillow and NumPy installed:

```
node tools/still/render.cjs http://127.0.0.1:4173 out 3840 2160
python3 tools/still/stitch.py out room-8k.png
```

Sizes are CSS pixels at two device pixels each, so this writes 7680 x 4320. Bloom and vignette act on the whole picture and cannot be tiled: the tiles leave them out and the stitch puts them back. On a machine without a GPU the render takes about half an hour.

## Live agent

The terminal talks to a backend named by `VITE_SIGNOFF_API` (see `.env.example`). No model token is ever in the browser. With the variable unset the room works and the terminal says the model is not connected.

The backend contract, as `src/terminal/client.ts` implements it:

- `GET /health` answers `{"model": "live" | "waking" | "down"}`.
- `POST /turn` takes `{"session_id": string | null}` plus one of `{"input": string}`, `{"decision": "approve" | "deny"}` or `{"answer": string}`, and answers with server-sent events, one JSON object per `data:` frame: `session`, `token`, `tool_call`, `tool_result`, `approval_request`, `question`, `error`, `done`.

## Credits

The room, its textures and its shaders in `src/scene` are built in code in this repository. No code, texture or scene data from another site is included.

The laptop is "MacBook Neo" by Ranguel, https://sketchfab.com/3d-models/f3dd26684f114b1baffd1b0800876627, licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). It is a fan-made model, not an Apple asset. The file in `public/models` is Sketchfab's GLB export with 1024 px textures, unmodified; at load the scene places it at 1.2 times its size, shows the terminal on its display, raises the roughness of the body metal, darkens the cover glass and halves the brightness of the other surface colours so the keys stay readable under the desk spot.

The desk is "Sci-Fi Table" by nenkea, https://sketchfab.com/3d-models/05de9f03e78449ad8691715f02b74839, licensed under CC BY 4.0. The file in `public/models` is unmodified; at load the scene resizes it to a 1.9 m by 0.82 m top at desk height (not a uniform scale) and brightens its light strips.

The look of the room (blue panelled walls, lit shelving, a lobed rug, plywood chairs) follows a reference photo of a blue showroom supplied by the project owner. Every object in the room is modelled in code here; nothing is taken from the photo.

Ambient light and reflections come from a box of flat colour cards built in code (`RoomLight` in `src/App.tsx`); no HDRI file is used.

The idea of a personal desk at a window that you step into comes from Felix Rieseberg's site, https://felixrieseberg.com. Nothing from that site is reused here.

Fonts: JetBrains Mono and Inter, both under the SIL Open Font License 1.1, loaded from Google Fonts.
