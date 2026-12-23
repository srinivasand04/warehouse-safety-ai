/**
 * Floor meters (x right, y up on the plan, z height) -> three.js (y is height).
 * z = -y keeps the world right-handed; without the minus the hall would be a mirror image.
 */
export function toThree(x: number, y: number, height = 0): [number, number, number] {
  return [x, height, -y];
}

/** heading_deg is counter-clockwise from +x, which is rotation.y for a model that faces +x. */
export function headingToRotation(headingDeg: number): number {
  return (headingDeg * Math.PI) / 180;
}

/** Shortest way from angle a to angle b, so that a turn over 180 degrees does not spin around. */
export function angleDelta(a: number, b: number): number {
  return Math.atan2(Math.sin(b - a), Math.cos(b - a));
}
