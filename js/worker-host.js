// Haupt-Thread-Seite des Workers: dieselben Methoden wie ModelHost, nur über postMessage.

export class WorkerHost {
  constructor() {
    this.worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    this.pending = new Map();
    this.nextId = 1;
    this.worker.onmessage = ({ data }) => {
      const p = this.pending.get(data.id);
      if (!p) return;
      this.pending.delete(data.id);
      if (data.ok) p.resolve(data.result);
      else p.reject(new Error(data.error));
    };
    this.worker.onerror = (e) => {
      const err = new Error("Worker-Fehler: " + (e.message || "unbekannt"));
      for (const p of this.pending.values()) p.reject(err);
      this.pending.clear();
    };
  }

  _call(msg, transfer = []) {
    return new Promise((resolve, reject) => {
      const id = this.nextId++;
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...msg, id }, transfer);
    });
  }

  /** wasmBinary wird kopiert, der Haupt-Thread braucht seine eigene Kopie. */
  init(args) {
    return this._call({ op: "init", args });
  }

  /** bytes wird an den Worker übergeben und ist danach im Haupt-Thread leer. */
  load(name, bytes) {
    return this._call({ op: "load", name, bytes }, [bytes.buffer]);
  }

  /** input.rgba wird an den Worker übergeben. */
  run(name, input) {
    return this._call({ op: "run", name, input }, [input.rgba.buffer]);
  }

  reset(name) {
    return this._call({ op: "reset", name });
  }

  terminate() {
    this.worker.terminate();
  }
}
