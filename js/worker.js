// Web Worker für Modelle, die parallel zum Haupt-Thread rechnen (meist Tiefe, ohne WebGPU auch
// die Segmentierung). Eigene onnxruntime-Instanz, Schnittstelle wie ModelHost.

import { ModelHost } from "./models.js";

const host = new ModelHost();

self.onmessage = async ({ data: msg }) => {
  try {
    let result;
    let transfer = [];
    if (msg.op === "init") result = await host.init(msg.args);
    else if (msg.op === "load") result = await host.load(msg.name, msg.bytes);
    else if (msg.op === "reset") result = await host.reset(msg.name);
    else if (msg.op === "run") {
      result = await host.run(msg.name, msg.input);
      transfer = [result.data.buffer];
    }
    self.postMessage({ id: msg.id, ok: true, result }, transfer);
  } catch (e) {
    self.postMessage({ id: msg.id, ok: false, error: String(e?.message || e) });
  }
};
