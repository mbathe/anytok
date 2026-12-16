"use strict";

const fs = require("node:fs");
const path = require("node:path");

function loadNativeAddon() {
  const platformArch = `${process.platform}-${process.arch}`;
  const candidates = [
    `anytok.${platformArch}-gnu.node`,
    `anytok.${platformArch}-musl.node`,
    `anytok.${platformArch}-msvc.node`,
    `anytok.${platformArch}.node`,
    "anytok.node",
  ];
  for (const file of candidates) {
    const full = path.join(__dirname, file);
    if (fs.existsSync(full)) {
      return require(full);
    }
  }
  throw new Error(
    `Failed to locate native anytok N-API addon for ${platformArch} in ${__dirname}`
  );
}

module.exports = loadNativeAddon();
