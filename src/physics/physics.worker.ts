import type { PartTransform, PhysicsParams, SolverTelemetry, TopologyGraph } from "../core/types";
import { YarnPhysicsSolver } from "./solver";

export type WorkerRequest =
  | {
      type: "load";
      graph: TopologyGraph;
      params: PhysicsParams;
      activeRoundLimit: number;
      hoodGraph?: TopologyGraph | null;
      hoodTransform?: PartTransform;
    }
  | { type: "hoodOverlay"; hoodGraph: TopologyGraph | null; hoodTransform?: PartTransform }
  | { type: "params"; params: Partial<PhysicsParams> }
  | { type: "roundLimit"; limit: number }
  | { type: "grabStart"; nodeId: number; x: number; y: number; z: number; partId?: string }
  | { type: "grabMove"; x: number; y: number; z: number }
  | { type: "grabEnd" }
  | { type: "step"; substeps?: number };

export type WorkerResponse = {
  type: "frame";
  positions: Float32Array;
  strain: Float32Array;
  gapRisk: Float32Array;
  hoodPositions?: Float32Array;
  telemetry: SolverTelemetry;
};

const solver = new YarnPhysicsSolver();

function emitFrame(): void {
  const positions = new Float32Array(solver.pos);
  const strain = new Float32Array(solver.strain);
  const gapRisk = new Float32Array(solver.gapRisk);
  const hoodPositions = solver.hoodCloth.isActive() ? new Float32Array(solver.hoodCloth.pos) : undefined;
  const msg: WorkerResponse = {
    type: "frame",
    positions,
    strain,
    gapRisk,
    hoodPositions,
    telemetry: solver.lastTelemetry
  };
  const transfers: Transferable[] = [positions.buffer, strain.buffer, gapRisk.buffer];
  if (hoodPositions) transfers.push(hoodPositions.buffer);
  (self as unknown as DedicatedWorkerGlobalScope).postMessage(msg, transfers);
}

self.onmessage = (ev: MessageEvent<WorkerRequest>) => {
  const req = ev.data;
  switch (req.type) {
    case "load":
      solver.loadTopology(req.graph, req.params);
      solver.setActiveRoundLimit(req.activeRoundLimit);
      if (req.hoodGraph) solver.setHoodOverlay(req.hoodGraph, req.hoodTransform);
      solver.step(1);
      emitFrame();
      break;
    case "hoodOverlay":
      solver.setHoodOverlay(req.hoodGraph, req.hoodTransform);
      solver.step(2);
      emitFrame();
      break;
    case "params":
      solver.updateParams(req.params);
      break;
    case "roundLimit":
      solver.setActiveRoundLimit(req.limit);
      solver.step(2);
      emitFrame();
      break;
    case "grabStart":
      solver.startGrab(req.nodeId, req.x, req.y, req.z, req.partId);
      break;
    case "grabMove":
      solver.moveGrab(req.x, req.y, req.z);
      break;
    case "grabEnd":
      solver.endGrab();
      break;
    case "step":
      solver.step(req.substeps ?? 2);
      emitFrame();
      break;
  }
};
