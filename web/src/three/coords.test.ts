import { Vector3 } from "three";
import { angleDelta, headingToRotation, toThree } from "./coords";

const v = (x: number, y: number, z = 0) => new Vector3(...toThree(x, y, z));

describe("floor -> three.js", () => {
  it("is not a mirror image: x cross y still points up", () => {
    expect(v(1, 0).cross(v(0, 1)).toArray().map((n) => n + 0)).toEqual([0, 1, 0]);
  });

  it("turns a model that faces +x into its floor heading", () => {
    const facing = new Vector3(1, 0, 0).applyAxisAngle(new Vector3(0, 1, 0), headingToRotation(90));
    expect(facing.distanceTo(v(0, 1))).toBeLessThan(1e-9);
  });

  it("turns the short way across 180 degrees", () => {
    expect(angleDelta(headingToRotation(170), headingToRotation(-170))).toBeCloseTo(Math.PI / 9);
  });
});
