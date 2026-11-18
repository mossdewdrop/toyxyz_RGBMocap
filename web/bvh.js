// BVH reading and forward kinematics for the browser viewer.
//
// Kept free of any DOM so the same code can be checked against the reference
// parser from the command line. Matrices are row-major here; only the camera
// matrix is transposed for WebGL. Channels are applied in the order the file
// lists them, each about the joint's own axes, exactly as importers do.
(function (root) {
  "use strict";

  function parseBvh(text) {
    const lines = text.split(/\r?\n/);
    const joints = [];
    const stack = [];
    let pending = -1;
    let endSite = false;
    let inEndSite = false;
    for (let index = 0; index < lines.length; index += 1) {
      const line = lines[index].trim();
      if (!line) continue;
      if (line.startsWith("ROOT ") || line.startsWith("JOINT ")) {
        joints.push({
          name: line.split(/\s+/)[1],
          parent: stack.length ? stack[stack.length - 1] : -1,
          offset: [0, 0, 0],
          channels: [],
          endSite: null,
        });
        pending = joints.length - 1;
        endSite = false;
        continue;
      }
      if (line === "{") {
        if (endSite) {
          // The End Site block belongs to the joint that is already open, so it
          // must not push or pop the joint stack.
          endSite = false;
          inEndSite = true;
        } else if (pending >= 0) {
          stack.push(pending);
          pending = -1;
        }
        continue;
      }
      if (line === "End Site") {
        endSite = true;
        continue;
      }
      if (line === "}") {
        if (inEndSite) inEndSite = false;
        else if (stack.length) stack.pop();
        continue;
      }
      if (line.startsWith("OFFSET ")) {
        const values = line.split(/\s+/).slice(1, 4).map(Number);
        if (stack.length) {
          const joint = joints[stack[stack.length - 1]];
          if (inEndSite) joint.endSite = values;
          else joint.offset = values;
        }
        continue;
      }
      if (line.startsWith("CHANNELS ")) {
        if (stack.length) joints[stack[stack.length - 1]].channels = line.split(/\s+/).slice(2);
        continue;
      }
      if (line === "MOTION") {
        const frames = parseInt(((lines[index + 1] || "").split(":")[1] || "0").trim(), 10) || 0;
        const frameTime =
          parseFloat(((lines[index + 2] || "").split(":")[1] || "0").trim()) || 1 / 30;
        const rows = [];
        for (let frame = 0; frame < frames; frame += 1)
          rows.push(((lines[index + 3 + frame] || "").trim()).split(/\s+/).map(Number));
        return { joints, frames: rows, frameTime };
      }
    }
    throw new Error("no MOTION section");
  }

  function identity() {
    return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  }

  // Row-major: out[r*4+c] = sum over k of a[r*4+k] * b[k*4+c].
  function multiply(a, b) {
    const out = new Array(16).fill(0);
    for (let row = 0; row < 4; row += 1)
      for (let column = 0; column < 4; column += 1) {
        let sum = 0;
        for (let step = 0; step < 4; step += 1) sum += a[row * 4 + step] * b[step * 4 + column];
        out[row * 4 + column] = sum;
      }
    return out;
  }

  function rotation(axis, radians) {
    const c = Math.cos(radians);
    const s = Math.sin(radians);
    const m = identity();
    if (axis === 0) {
      m[5] = c;
      m[6] = -s;
      m[9] = s;
      m[10] = c;
    } else if (axis === 1) {
      m[0] = c;
      m[2] = s;
      m[8] = -s;
      m[10] = c;
    } else {
      m[0] = c;
      m[1] = -s;
      m[4] = s;
      m[5] = c;
    }
    return m;
  }

  function translation(x, y, z) {
    const m = identity();
    m[3] = x;
    m[7] = y;
    m[11] = z;
    return m;
  }

  function position(m) {
    return [m[3], m[7], m[11]];
  }

  // Rotates a local offset by a row-major 4x4 and returns the world point.
  function transform(m, point) {
    return [
      m[0] * point[0] + m[1] * point[1] + m[2] * point[2] + m[3],
      m[4] * point[0] + m[5] * point[1] + m[6] * point[2] + m[7],
      m[8] * point[0] + m[9] * point[1] + m[10] * point[2] + m[11],
    ];
  }

  function poseAt(parsed, frameIndex) {
    const row = parsed.frames[frameIndex] || [];
    const world = [];
    let cursor = 0;
    for (let joint = 0; joint < parsed.joints.length; joint += 1) {
      const definition = parsed.joints[joint];
      let local = identity();
      const rootPosition = [0, 0, 0];
      for (const channel of definition.channels) {
        const value = row[cursor];
        cursor += 1;
        if (channel === "Xposition") rootPosition[0] = value;
        else if (channel === "Yposition") rootPosition[1] = value;
        else if (channel === "Zposition") rootPosition[2] = value;
        else local = multiply(local, rotation(channel[0] === "X" ? 0 : channel[0] === "Y" ? 1 : 2,
                                              (value * Math.PI) / 180));
      }
      const base = definition.parent < 0 ? rootPosition : definition.offset;
      // The offset is in the parent's frame, so it is part of the local transform.
      const placement = multiply(translation(base[0], base[1], base[2]), local);
      world[joint] = multiply(world[definition.parent] || identity(), placement);
    }
    return world;
  }

  // WebGL wants column-major, so the camera matrix is transposed on the way out.
  function columnMajor(m) {
    const out = new Array(16);
    for (let row = 0; row < 4; row += 1)
      for (let column = 0; column < 4; column += 1) out[column * 4 + row] = m[row * 4 + column];
    return out;
  }

  const api = { parseBvh, poseAt, multiply, identity, rotation, translation, position, transform,
                columnMajor };
  root.BvhView = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
