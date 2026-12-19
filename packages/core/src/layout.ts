// Shared room geometry: every room is laid out around the same two portals, so any room can follow any other in the
// promenade loop. Units are metres; +Y is up; the walkway runs along Z through X = 0.

/** Z of the entrance portal (you arrive here, facing -Z into the room). */
export const ENTRANCE_Z = 36.25;
/** Z of the exit portal (you leave through here, toward the next room). */
export const EXIT_Z = -36.25;

/** Radius of the round portal opening. */
export const PORTAL_RADIUS = 2.4;
/** Height of the portal opening's centre above the floor at the portal. */
export const PORTAL_CENTER_Y = 2.55;

/** Eye height above the player's feet. */
export const EYE_HEIGHT = 1.68;

/** Where players may walk unless a room calls `ctx.setWalkBounds(...)`. Falling below `minY` respawns the player. */
export const DEFAULT_WALK_BOUNDS = { minX: -95, maxX: 95, minZ: -95, maxZ: 95, minY: -50, maxY: 120 } as const;
