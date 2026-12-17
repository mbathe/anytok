import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const native = require("./index.js");

export const {
  version,
  isExactModel,
  countRaw,
  countBatch,
  count,
  xray,
  xrayFast,
  XraySession,
  compare,
  audit,
  fit,
  sync,
  listModels,
} = native;

export default native;
