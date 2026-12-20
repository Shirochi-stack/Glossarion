// The Halgakos art and the GUI previews (rust/installer/art), imported so Vite bundles them into the exe.
import welcome from "../art/halgakos_welcome.webp";
import picking from "../art/halgakos_picking.webp";
import working from "../art/halgakos_working.webp";
import done from "../art/halgakos_done.webp";
import pyside6 from "../art/preview_pyside6.webp";
import flet from "../art/preview_flet.webp";
import rust from "../art/preview_rust.webp";

export const HALGAKOS = { welcome, picking, working, done };
export const PREVIEWS = { pyside6, flet, rust } as const;
